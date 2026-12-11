#!/usr/bin/env python3
"""Việc 3: sinh benchmark v2 từ bộ quy tắc v2, mọi nhãn chuẩn do LegalSCM tính.

Nguyên tắc
  * Câu hỏi = tình huống (dữ kiện gốc) [+ giả định can thiệp] + câu hỏi mở hoặc nhận định cần đánh giá.
    Tình huống chỉ nêu dữ kiện gốc, không nêu các sự kiện trung gian của chuỗi suy luận.
  * Nhãn của nhận định: duyệt mọi cách gán TRUE/FALSE cho các dữ kiện "chưa xác định".
    Đúng ở mọi cách gán -> SUPPORTED; sai ở mọi cách gán -> REJECT_DIRECT_CLAIM (nhận định bị bác bỏ);
    phụ thuộc vào dữ kiện chưa biết -> UNCERTAIN.
  * Can thiệp: do(X_m = FALSE) trên sự kiện trung gian; ghi kèm kết luận của phép xóa nút tô-pô để chẩn đoán.
  * Mỗi cụm (điều luật hoặc chuỗi) bị giới hạn số câu; chia dev/test theo cụm.
Chạy:  .venv-v2/bin/python tools/benchmark_v2/generate.py
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render as R  # noqa: E402
from kb import (AGE_14_16, AGE_UNDER_14, AGE_UNDER_18, CLASS_EVENT, CLASS_RANK, DIEU12_K2, DIEU14_K2, KB,  # noqa: E402
                YEARS, F, ROOT, T, stv)

OUT = ROOT / "data" / "v2" / "benchmark"
VERSION = "3.1-v2-legalscm-gold-branching"
EXPIRED = "khong_bi_truy_cuu_trach_nhiem_hinh_su"
NO_LIMIT = "khong_ap_dung_thoi_hieu_truy_cuu_trach_nhiem_hinh_su"
PREP_LIABLE = "chiu_trach_nhiem_hinh_su__ve_chuan_bi_pham_toi"
PREP_ACT = "tim_kiem_sua_soan_cong_cu_phuong_tien_de_thuc_hien_toi_pham"
PREP_ACTS = [PREP_ACT, "tao_ra_dieu_kien_khac_de_thuc_hien_toi_pham", "thanh_lap_tham_gia_nhom_toi_pham"]
ORG_CAUSE, ORG_MEDIATOR, ORG_CIRC = "dong_pham_co_su_cau_ket_chat_che", "pham_toi_co_to_chuc", "co_to_chuc"
TPNH_CAUSE, TPNH = "da_tai_pham_chua_xoa_an_tich_va_lai_co_y_pham_toi", "tai_pham_nguy_hiem"
TRUY_NA = "tron_tranh_va_bi_truy_na"
NO_LIMIT_ARTS = set(range(108, 123)) | set(range(421, 426))
VERDICT = {"SUPPORTED": "Đúng", "REJECT_DIRECT_CLAIM": "Sai", "UNCERTAIN": "Chưa đủ căn cứ để kết luận"}
QUOTA = {  # (họ câu hỏi, biến thể): số câu mục tiêu
    ("frame_open", "S"): 45, ("frame_claim", "S"): 30, ("frame_claim", "R"): 30, ("frame_claim", "U"): 30,
    ("crime_class", "S"): 20, ("crime_class", "R"): 15, ("crime_class", "U"): 10,
    ("limitation", "S"): 15, ("limitation", "R_short"): 10, ("limitation", "R_dieu28"): 10,
    ("limitation", "U"): 10, ("limitation", "open"): 10,
    ("age", "S"): 12, ("age", "R_unlisted"): 10, ("age", "R_class"): 8, ("age", "R_under14"): 5, ("age", "U"): 10,
    # Điều 39, 40: khả năng bị phạt tù chung thân / tử hình (họ riêng để không chiếm chỗ của họ "age")
    ("penalty_option", "S_adult_life"): 8, ("penalty_option", "S_adult_death"): 4,
    ("penalty_option", "R_17_life"): 8, ("penalty_option", "R_17_death"): 4,
    ("penalty_option", "R_15_life"): 5, ("penalty_option", "R_15_death"): 3,
    # họ câu hỏi nhiều nhánh: hội tụ, nhánh cạnh tranh, một tình huống hai hệ quả
    ("convergence", "S_remove_one"): 15, ("convergence", "R_remove_both"): 10,
    ("competing", "R_lower"): 15, ("competing", "open"): 10, ("competing", "S_switch"): 15, ("competing", "R_switch"): 10,
    ("multi_consequence", "S"): 10, ("multi_consequence", "R_limit"): 10,
    ("preparation", "S"): 8, ("preparation", "R_unlisted"): 7, ("preparation", "S_age"): 2, ("preparation", "R_age"): 6,
    ("intervention", "org_N"): 15, ("intervention", "org_NN"): 12, ("intervention", "tpnh_N"): 10,
    ("intervention", "tpnh_NN"): 8, ("intervention", "class_N"): 10, ("intervention", "prep_N"): 5,
    ("intervention", "chain_N"): 10, ("intervention", "chain_NN"): 10,
    ("direct_edge", "R"): 15, ("direct_edge", "S"): 5,
    ("modality", "S"): 10, ("modality", "U"): 12, ("modality", "S_decided"): 8, ("modality", "R_missing"): 10,
    ("bridge_event", "S"): 20,
}


class Gen:
    def __init__(self, kb: KB, seed: int, cap_family_article: int, cap_article: int):
        self.kb, self.rng = kb, random.Random(seed)
        self.items: list[dict] = []
        self.cap_fa, self.cap_a = cap_family_article, cap_article
        self.used_fa, self.used_a = collections.Counter(), collections.Counter()
        self.skips = collections.Counter()
        self.seen_q: set[str] = set()

    # ------------------------------------------------------------- nhãn
    def holds(self, res, spec: dict) -> bool:
        t = spec["type"]
        if t in ("STATE_TRUE", "OPEN"):
            return res.state_of(spec["event"]) is T
        if t == "ALL_TRUE":  # nhận định ghép nhiều hệ quả: đúng khi mọi hệ quả đều đúng
            return all(res.state_of(e) is T for e in spec["events"])
        if t == "DIRECT_RULE":
            act = set(res.activated_rule_ids)
            return any(r["rule_id"] in act and [c["event_id"] for c in r["conditions"]] == [spec["source"]]
                       for r in self.kb.by_effect.get(spec["event"], ()))
        raise ValueError(t)

    def decide(self, facts, unknown, do, spec):
        ctx = {f: T for f in facts}
        worlds = []
        for mask in range(2 ** len(unknown)):
            c = dict(ctx)
            for i, u in enumerate(unknown):
                c[u] = T if mask >> i & 1 else F
            res = self.kb.infer(c, do)
            worlds.append((c, res, self.holds(res, spec)))
        vals = [w[2] for w in worlds]
        d = "SUPPORTED" if all(vals) else "REJECT_DIRECT_CLAIM" if not any(vals) else "UNCERTAIN"
        return d, worlds

    # ------------------------------------------------------------- cụm
    def can_use(self, family: str, cluster: str, cap=None) -> bool:
        return self.used_fa[(family, cluster)] < (cap or self.cap_fa) and self.used_a[cluster] < max(self.cap_a, cap or 0)

    # ------------------------------------------------------------- mục
    def add(self, family, variant, cluster, *, facts, unknown=(), do=None, spec, expect, claim_text=None,
            ask_text=None, evidence, starts, answer, extra=None, age_unknown=False, notes="", cite=(), cap=None,
            evidence_world="factual"):
        """evidence_world: với câu can thiệp, lấy bằng chứng ở thế giới thực tế ("factual", mặc định) hay ở
        thế giới sau can thiệp ("counterfactual", dùng khi hệ quả chỉ xuất hiện sau can thiệp)."""
        if not self.can_use(family, cluster, cap):
            self.skips["cluster_cap"] += 1
            return False
        facts = sorted(set(facts))
        bad = [f for f in facts if not (R.good_name(self.kb, f) or f in R.SPECIAL or re.match(r"d\d+__hanh_vi$", f)
                                        or f.startswith("muc_dich_thuc_hien_toi_pham_dieu_")
                                        or f in (AGE_14_16, AGE_UNDER_14, AGE_UNDER_18)
                                        or f.startswith("da_qua_"))]
        if bad:
            self.skips["bad_fact_name"] += 1
            return False
        unknown = list(unknown)
        dims = collections.Counter(R.dimension(R.fact(self.kb, f)) for f in [*facts, *unknown]
                                   if self.kb.events.get(f, {}).get("kind") == "CIRCUMSTANCE")
        if any(d and n > 1 for d, n in dims.items()):
            self.skips["same_dimension_conflict"] += 1
            return False
        decision, worlds = self.decide(facts, unknown, do, spec)
        if decision != expect:
            self.skips[f"label_mismatch:{family}:{variant}"] += 1
            return False
        # thế giới làm bằng chứng: có can thiệp -> thế giới thực tế (chưa can thiệp);
        # ngược lại thế giới có nhận định đúng (nếu có), không thì thế giới đầu tiên
        ctx, res, _ = next((w for w in worlds if w[2]), worlds[0])
        if do and evidence_world == "factual":
            res = self.kb.infer(ctx)
        if evidence is not None and res.state_of(evidence) is not T:
            self.skips[f"evidence_not_true:{family}:{variant}"] += 1
            return False
        proof = [] if evidence is None else [rid for rid in self.kb.proof(res, evidence)
                                             if "FACT_ENTAILMENT" not in self.kb.rule[rid]["metadata"]["transform_tags"]]
        if decision == "REJECT_DIRECT_CLAIM" and not do and spec.get("event"):
            for b in self.kb.blockers(worlds[0][1], spec["event"]):
                if b["rule_id"] not in proof:
                    proof.append(b["rule_id"])
        path = None
        for s in list(starts) + sorted(f for f, v in ctx.items() if v is T and f not in starts):
            if s in ctx and ctx[s] is T:
                path = self.kb.active_path(res, s, evidence)
                if path:
                    break
        path = path or []
        if evidence is None:
            evidence = spec.get("event")
        un_txt = [u for u in unknown if u != AGE_14_16]
        q_parts = [R.scenario(self.kb, facts, unknown=un_txt, age_unknown=age_unknown or AGE_14_16 in unknown)]
        if do:
            q_parts.append(R.interventions(self.kb, list(do)))
        q_parts.append(R.claim(claim_text) if claim_text else R.ask(ask_text))
        question = " ".join(q_parts)
        if question in self.seen_q:
            self.skips["duplicate_question"] += 1
            return False
        self.seen_q.add(question)
        arts = []
        for rid in proof:
            a = str(self.kb.rule[rid]["article_id"])
            if a not in arts:
                arts.append(a)
        for a in cite:
            if str(a) not in arts:
                arts.append(str(a))
        arts = sorted(arts, key=int)
        chain = [path[0][0]] + [v for _, v, _ in path] if path else [evidence]
        gold_path = [{"hop": i + 1, "source_event_id": u, "source_event_name": R.name(self.kb, u),
                      "target_event_id": v, "target_event_name": R.name(self.kb, v), "rule_id": rid,
                      "article_id": str(self.kb.rule[rid]["article_id"])} for i, (u, v, rid) in enumerate(path)]
        n_art_path = len({p["article_id"] for p in gold_path})
        diff_score = round(min(5.0, 1 + 0.45 * len(path) + 0.6 * max(0, n_art_path - 1) + 0.8 * len(unknown)
                               + (1.0 if do else 0) + (0.5 if family == "direct_edge" else 0)), 2)
        level = "hard" if diff_score >= 3.5 else "medium" if diff_score >= 2.2 else "easy"
        qid = f"BLHS_V2_{len(self.items) + 1:04d}"
        item = {
            "id": qid, "question": question, "answer": answer, "question_type": family, "variant": variant,
            "hop_count": len(path), "is_answerable": decision != "UNCERTAIN", "expected_label": decision,
            "difficulty": level, "cluster_id": cluster,
            "supporting_event_chain": [{"event_id": e, "event_name": R.name(self.kb, e)} for e in chain],
            "supporting_rule_ids": proof, "supporting_article_ids": arts,
            "expected_citations": [f"Điều {a}" for a in arts],
            "evaluation": {
                "gold_rule_ids": proof, "gold_article_ids": arts,
                "gold_event_ids": chain, "gold_event_names": [R.name(self.kb, e) for e in chain],
                "gold_events": [{"event_id": e, "event_name": R.name(self.kb, e), "position": i} for i, e in enumerate(chain)],
                "gold_path": gold_path,
                "gold_final_event": {"event_id": evidence, "event_name": R.name(self.kb, evidence)},
                "gold_decision": decision, "gold_answer": answer,
                "gold_citations": [f"Điều {a}" for a in arts],
                "requires_counterfactual": bool(do) or family == "direct_edge",
                "counterfactual_verification_target": extra.get("cf") if extra else None,
                "answerability": {"is_answerable": decision != "UNCERTAIN", "expected_label": decision},
                "difficulty": {"overall_score": diff_score, "overall_level": level, "hops": len(path),
                               "articles_on_path": n_art_path, "unknown_facts": len(unknown), "intervention": bool(do)},
                "gold_spec": {"facts": facts, "unknown": unknown,
                              "do": {k: v.value.upper() for k, v in (do or {}).items()}, "claim": spec},
            },
            "notes": notes,
        }
        if extra:
            item["evaluation"].update({k: v for k, v in extra.items() if k != "cf"})
        self.items.append(item)
        self.used_fa[(family, cluster)] += 1
        self.used_a[cluster] += 1
        return True

    # ------------------------------------------------------------- tiện ích
    def explain_txt(self, item_chain: list[str]) -> str:
        return " → ".join(R.short(self.kb, e) for e in item_chain)

    def offense_slots(self, *, aggravated=None):
        slots = []
        for X in self.kb.offense_articles():
            fr = self.kb.frames(X)
            for k in sorted(fr):
                if not self.kb.crime_class(X, k) or not R.ptext(self.kb, X, k):
                    continue
                if aggravated is True and k == min(fr):
                    continue
                if aggravated is False and k != min(fr):
                    continue
                slots.append((X, k))
        self.rng.shuffle(slots)
        return slots

    def facts_for(self, X, k, **kw):
        kf = self.kb.khoan_facts(X, k, self.rng, **kw)
        if not kf:
            return None
        facts, r, d = kf
        if not self.kb.only_frame({f: T for f in facts}, X, k):
            return None
        return facts, r, d

    def frame_answer(self, X, k, facts, d):
        why = "; ".join(R.fact(self.kb, x) for x in d) or "hành vi thỏa mãn dấu hiệu cơ bản của tội"
        return f"khung hình phạt khoản {k} Điều {X}: {R.ptext(self.kb, X, k)} (vì {why})"

    # ============================================================ các họ câu hỏi
    def fam_frame(self):
        q = QUOTA
        for X, k in self.offense_slots():
            if self.quota_done("frame_open", "S") and self.quota_done("frame_claim", "S") \
                    and self.quota_done("frame_claim", "R") and self.quota_done("frame_claim", "U"):
                return
            fr = self.kb.frames(X)
            k0 = min(fr)
            got = self.facts_for(X, k)
            if not got:
                self.skips["no_facts"] += 1
                continue
            facts, r, d = got
            ev = self.kb.frame_event(X, k)
            ans = self.frame_answer(X, k, facts, d)
            if not self.quota_done("frame_open", "S"):
                self.add("frame_open", "S", f"art:{X}", facts=facts, spec={"type": "OPEN", "event": ev},
                         expect="SUPPORTED", ask_text=R.Q_FRAME, evidence=ev, starts=d,
                         answer=f"Người này bị xử lý theo {ans}. Căn cứ: Điều {X}.")
                continue
            if k != k0 and not self.quota_done("frame_claim", "R") and self.rng.random() < 0.5:
                self.add("frame_claim", "R", f"art:{X}", facts=facts, spec={"type": "STATE_TRUE", "event": self.kb.frame_event(X, k0)},
                         expect="REJECT_DIRECT_CLAIM", claim_text=R.c_frame(self.kb, X, k0), evidence=ev, starts=d,
                         answer=f"Sai. Do có tình tiết {', '.join(R.fact(self.kb, x) for x in d)}, người này bị xử lý theo "
                                f"khung khoản {k} Điều {X} ({R.ptext(self.kb, X, k)}), không phải khung khoản {k0}.")
                continue
            if k != k0 and len(d) == 1 and not R.dimension(R.fact(self.kb, d[0])) and not self.quota_done("frame_claim", "U"):
                base = self.kb.base_facts(X, self.rng)
                if base:
                    ctx = set(base[0]) | (set(facts) - set(d))
                    claim_k = self.rng.choice([k0, k])
                    self.add("frame_claim", "U", f"art:{X}", facts=ctx, unknown=d,
                             spec={"type": "STATE_TRUE", "event": self.kb.frame_event(X, claim_k)}, expect="UNCERTAIN",
                             claim_text=R.c_frame(self.kb, X, claim_k), evidence=self.kb.frame_event(X, claim_k),
                             starts=list(d) + sorted(base[0]),
                             answer=f"Chưa đủ căn cứ để kết luận. Nếu có tình tiết “{R.fact(self.kb, d[0])}” thì áp dụng khung "
                                    f"khoản {k} Điều {X} ({R.ptext(self.kb, X, k)}); nếu không thì áp dụng khung khoản {k0} "
                                    f"({R.ptext(self.kb, X, k0)}).")
                    continue
            if not self.quota_done("frame_claim", "S"):
                self.add("frame_claim", "S", f"art:{X}", facts=facts, spec={"type": "STATE_TRUE", "event": ev},
                         expect="SUPPORTED", claim_text=R.c_frame(self.kb, X, k), evidence=ev, starts=d,
                         answer=f"Đúng. Người này bị xử lý theo {ans}. Căn cứ: Điều {X}.")

    def fam_class(self):
        for X, k in self.offense_slots():
            if all(self.quota_done("crime_class", v) for v in ("S", "R", "U")):
                return
            got = self.facts_for(X, k)
            if not got:
                continue
            facts, r, d = got
            C = self.kb.crime_class(X, k)
            ev = CLASS_EVENT[C]
            if not self.quota_done("crime_class", "S"):
                self.add("crime_class", "S", f"art:{X}", facts=facts, spec={"type": "STATE_TRUE", "event": ev},
                         expect="SUPPORTED", claim_text=R.c_class(C), evidence=ev, starts=d,
                         answer=f"Đúng. Người này bị xử lý theo khung khoản {k} Điều {X} ({R.ptext(self.kb, X, k)}); "
                                f"theo Điều 9, mức cao nhất của khung này thuộc {R.CLASS_VI[C]}.")
                continue
            if not self.quota_done("crime_class", "R"):
                other = self.rng.choice([c for c in CLASS_EVENT if c != C])
                self.add("crime_class", "R", f"art:{X}", facts=facts, spec={"type": "STATE_TRUE", "event": CLASS_EVENT[other]},
                         expect="REJECT_DIRECT_CLAIM", claim_text=R.c_class(other), evidence=ev, starts=d,
                         answer=f"Sai. Khung áp dụng là khoản {k} Điều {X} ({R.ptext(self.kb, X, k)}), nên theo Điều 9 "
                                f"đây là {R.CLASS_VI[C]}, không phải {R.CLASS_VI[other]}.")
                continue
            fr = self.kb.frames(X)
            k0 = min(fr)
            if k != k0 and len(d) == 1 and not R.dimension(R.fact(self.kb, d[0])) and self.kb.crime_class(X, k0) != C \
                    and not self.quota_done("crime_class", "U"):
                base = self.kb.base_facts(X, self.rng)
                if base:
                    C0 = self.kb.crime_class(X, k0)
                    self.add("crime_class", "U", f"art:{X}", facts=set(base[0]) | (set(facts) - set(d)), unknown=d,
                             spec={"type": "STATE_TRUE", "event": CLASS_EVENT[C]}, expect="UNCERTAIN",
                             claim_text=R.c_class(C), evidence=ev, starts=list(d) + sorted(base[0]),
                             answer=f"Chưa đủ căn cứ để kết luận. Nếu có tình tiết “{R.fact(self.kb, d[0])}” thì đây là "
                                    f"{R.CLASS_VI[C]}; nếu không thì là {R.CLASS_VI[C0]}.")

    def fam_limitation(self):
        for X, k in self.offense_slots():
            if all(self.quota_done("limitation", v) for v in ("S", "R_short", "R_dieu28", "U", "open")):
                return
            got = self.facts_for(X, k)
            if not got:
                continue
            facts, r, d = got
            C = self.kb.crime_class(X, k)
            n = YEARS[C]
            th = f"thoi_hieu_truy_cuu_{n}_nam"
            in28 = X in NO_LIMIT_ARTS or (X in (353, 354) and k in (3, 4))
            if in28:
                if not self.quota_done("limitation", "R_dieu28"):
                    self.add("limitation", "R_dieu28", f"art:{X}", facts=set(facts) | {"da_qua_20_nam_ke_tu_ngay_thuc_hien_toi_pham"},
                             spec={"type": "STATE_TRUE", "event": EXPIRED}, expect="REJECT_DIRECT_CLAIM",
                             claim_text=R.C_EXPIRED, evidence=NO_LIMIT, starts=d,
                             answer=f"Sai. Tội tại Điều {X} thuộc trường hợp không áp dụng thời hiệu truy cứu trách nhiệm hình sự "
                                    f"(Điều 28), nên dù đã qua 20 năm người này vẫn có thể bị truy cứu.")
                continue
            passed = f"da_qua_{n}_nam_ke_tu_ngay_thuc_hien_toi_pham"
            choice = [v for v in ("S", "R_short", "U", "open") if not self.quota_done("limitation", v)]
            if not choice:
                continue
            v = self.rng.choice(choice)
            if v == "S":
                self.add("limitation", "S", f"art:{X}", facts=set(facts) | {passed}, spec={"type": "STATE_TRUE", "event": EXPIRED},
                         expect="SUPPORTED", claim_text=R.C_EXPIRED, evidence=EXPIRED, starts=d,
                         answer=f"Đúng. Khung áp dụng là khoản {k} Điều {X} ({R.ptext(self.kb, X, k)}), thuộc {R.CLASS_VI[C]} "
                                f"(Điều 9), nên thời hiệu là {n:02d} năm (Điều 27); đã qua {n:02d} năm nên hết thời hiệu.")
            elif v == "R_short" and CLASS_RANK[C] >= 2:
                m = YEARS[[c for c in CLASS_RANK if CLASS_RANK[c] == CLASS_RANK[C] - 1][0]]
                self.add("limitation", "R_short", f"art:{X}", facts=set(facts) | {f"da_qua_{m}_nam_ke_tu_ngay_thuc_hien_toi_pham"},
                         spec={"type": "STATE_TRUE", "event": EXPIRED}, expect="REJECT_DIRECT_CLAIM",
                         claim_text=R.C_EXPIRED, evidence=th, starts=d,
                         answer=f"Sai. Đây là {R.CLASS_VI[C]} (khung khoản {k} Điều {X}), thời hiệu là {n:02d} năm (Điều 27); "
                                f"mới qua {m:02d} năm nên chưa hết thời hiệu.")
            elif v == "U":
                self.add("limitation", "U", f"art:{X}", facts=set(facts) | {passed}, unknown=[TRUY_NA],
                         spec={"type": "STATE_TRUE", "event": EXPIRED}, expect="UNCERTAIN",
                         claim_text=R.C_EXPIRED, evidence=EXPIRED, starts=d,
                         answer=f"Chưa đủ căn cứ để kết luận. Thời hiệu là {n:02d} năm ({R.CLASS_VI[C]}) và đã qua {n:02d} năm, "
                                f"nhưng nếu người này cố tình trốn tránh và đã có quyết định truy nã thì thời hiệu được tính lại "
                                f"(Điều 27 khoản 3).")
            elif v == "open":
                self.add("limitation", "open", f"art:{X}", facts=facts, spec={"type": "OPEN", "event": th},
                         expect="SUPPORTED", ask_text=R.Q_LIMIT, evidence=th, starts=d,
                         answer=f"{n:02d} năm. Khung áp dụng là khoản {k} Điều {X} ({R.ptext(self.kb, X, k)}), thuộc "
                                f"{R.CLASS_VI[C]} (Điều 9), nên thời hiệu là {n:02d} năm (Điều 27).")

    def fam_age(self):
        for X, k in self.offense_slots():
            if all(self.quota_done("age", v) for v in ("S", "R_unlisted", "R_class", "R_under14", "U")):
                return
            got = self.facts_for(X, k)
            if not got:
                continue
            facts, r, d = got
            C = self.kb.crime_class(X, k)
            ev = self.kb.frame_event(X, k)
            no = f"d{X}__khong_chiu_tnhs_do_tuoi"
            listed = X in DIEU12_K2
            high = C in ("RAT_NGHIEM_TRONG", "DAC_BIET_NGHIEM_TRONG")
            claim = R.c_age_frame(self.kb, X, k)
            if listed and high:
                if not self.quota_done("age", "S"):
                    self.add("age", "S", f"art:{X}", facts=set(facts) | {AGE_14_16}, spec={"type": "STATE_TRUE", "event": ev},
                             expect="SUPPORTED", claim_text=claim, evidence=ev, starts=d,
                             answer=f"Đúng. Người từ đủ 14 đến dưới 16 tuổi phải chịu TNHS về {R.CLASS_VI[C]} tại Điều {X} "
                                    f"(Điều 12 khoản 2), theo khoản {k} Điều {X}.")
                elif not self.quota_done("age", "R_under14"):
                    self.add("age", "R_under14", f"art:{X}", facts=set(facts) | {AGE_UNDER_14}, spec={"type": "STATE_TRUE", "event": ev},
                             expect="REJECT_DIRECT_CLAIM", claim_text=claim, evidence=no, starts=[AGE_UNDER_14],
                             answer="Sai. Người chưa đủ 14 tuổi không phải chịu trách nhiệm hình sự (Điều 12).")
            elif listed and not high and not self.quota_done("age", "R_class"):
                self.add("age", "R_class", f"art:{X}", facts=set(facts) | {AGE_14_16}, spec={"type": "STATE_TRUE", "event": ev},
                         expect="REJECT_DIRECT_CLAIM", claim_text=claim, evidence=no, starts=[AGE_14_16],
                         answer=f"Sai. Khung áp dụng (khoản {k} Điều {X}) thuộc {R.CLASS_VI[C]}; người từ đủ 14 đến dưới 16 tuổi "
                                f"chỉ chịu TNHS về tội rất nghiêm trọng, đặc biệt nghiêm trọng tại các điều được liệt kê (Điều 12 khoản 2).")
            elif not listed:
                v = "R_unlisted" if not self.quota_done("age", "R_unlisted") and (self.quota_done("age", "U") or self.rng.random() < 0.5) else "U"
                if v == "R_unlisted":
                    self.add("age", "R_unlisted", f"art:{X}", facts=set(facts) | {AGE_14_16}, spec={"type": "STATE_TRUE", "event": ev},
                             expect="REJECT_DIRECT_CLAIM", claim_text=claim, evidence=no, starts=[AGE_14_16],
                             answer=f"Sai. Điều {X} không thuộc danh mục tại Điều 12 khoản 2, nên người từ đủ 14 đến dưới 16 tuổi "
                                    f"không phải chịu TNHS về tội này.")
                elif not self.quota_done("age", "U"):
                    self.add("age", "U", f"art:{X}", facts=facts, unknown=[AGE_14_16], spec={"type": "STATE_TRUE", "event": ev},
                             expect="UNCERTAIN", claim_text=claim, evidence=ev, starts=d,
                             answer=f"Chưa đủ căn cứ để kết luận. Nếu người này đã đủ 16 tuổi thì áp dụng khung khoản {k} Điều {X}; "
                                    f"nếu mới 15 tuổi thì không chịu TNHS vì Điều {X} không thuộc danh mục tại Điều 12 khoản 2.")

    def fam_penalty_option(self):
        """Điều 39, 40: khung có tù chung thân / tử hình chỉ là khả năng, và bị loại trừ với người dưới 18 tuổi.

        Nhánh rẽ ở tuổi: người 17 tuổi vẫn chịu TNHS theo khung (Điều 12 khoản 1) nhưng không bị tù chung thân,
        tử hình; người 15 tuổi chỉ chịu TNHS ở tội thuộc danh mục Điều 12 khoản 2.
        """
        variants = ("S_adult_life", "S_adult_death", "R_17_life", "R_17_death", "R_15_life", "R_15_death")
        for X, k in self.offense_slots(aggravated=None):
            if all(self.quota_done("penalty_option", v) for v in variants):
                return
            pen = self.kb.penalty(X, k)
            if not (pen.get("life_imprisonment") or pen.get("death_penalty")):
                continue
            got = self.facts_for(X, k)
            if not got:
                continue
            facts, r, d = got
            ev = self.kb.frame_event(X, k)
            base = ev[: -len("_khung")]
            options = [("life", base + "_tu_chung_than__co_the", R.C_LIFE, 39, "tù chung thân",
                        "không áp dụng hình phạt tù chung thân đối với người dưới 18 tuổi phạm tội (Điều 39)"),
                       ("death", base + "_tu_hinh__co_the", R.C_DEATH, 40, "tử hình",
                        "không áp dụng hình phạt tử hình đối với người dưới 18 tuổi khi phạm tội (Điều 40 khoản 2)")]
            listed_high = X in DIEU12_K2 and self.kb.crime_class(X, k) in ("RAT_NGHIEM_TRONG", "DAC_BIET_NGHIEM_TRONG")
            choices = []
            for kind, opt, claim, art, name, why in options:
                if opt not in self.kb.events:
                    continue
                choices.append((f"S_adult_{kind}", set(facts), "SUPPORTED", opt, claim, art,
                                f"Đúng. Hành vi thuộc khoản {k} Điều {X}; khung hình phạt của khoản này có {name} "
                                f"(Điều {art}), và tình huống không nêu trường hợp loại trừ nào."))
                choices.append((f"R_17_{kind}", set(facts) | {AGE_UNDER_18}, "REJECT_DIRECT_CLAIM", ev, claim, art,
                                f"Sai. Người đủ 16 tuổi chịu TNHS về mọi tội phạm (Điều 12 khoản 1), nên người này chịu TNHS "
                                f"theo khoản {k} Điều {X}; nhưng {why}."))
                if listed_high:
                    choices.append((f"R_15_{kind}", set(facts) | {AGE_14_16}, "REJECT_DIRECT_CLAIM", ev, claim, art,
                                    f"Sai. Người từ đủ 14 đến dưới 16 tuổi chịu TNHS theo khoản {k} Điều {X} "
                                    f"(Điều 12 khoản 2); nhưng {why}."))
            self.rng.shuffle(choices)
            for v, f2, expect, evidence, claim, art, answer in choices:
                if self.quota_done("penalty_option", v):
                    continue
                opt = base + ("_tu_chung_than__co_the" if v.endswith("life") else "_tu_hinh__co_the")
                if self.add("penalty_option", v, f"art:{X}", facts=f2, spec={"type": "STATE_TRUE", "event": opt},
                            expect=expect, claim_text=claim, evidence=evidence, starts=d, cite=[art], answer=answer):
                    break

    def fam_preparation(self):
        arts = [X for X in self.kb.offense_articles()
                if not re.search(r"(vô ý|thiếu trách nhiệm)", self.kb.raw[X]["article_title"].lower())]
        self.rng.shuffle(arts)
        for X in arts:
            if all(self.quota_done("preparation", v) for v in ("S", "R_unlisted", "S_age", "R_age")):
                return
            purpose = f"muc_dich_thuc_hien_toi_pham_dieu_{X}"
            act = self.rng.choice(PREP_ACTS)
            base = {act, purpose}
            if X in DIEU14_K2:
                if X in (123, 168) and not self.quota_done("preparation", "S_age"):
                    self.add("preparation", "S_age", f"art:{X}", facts=base | {AGE_14_16}, spec={"type": "STATE_TRUE", "event": PREP_LIABLE},
                             expect="SUPPORTED", claim_text=R.C_PREP, evidence=PREP_LIABLE, starts=[act],
                             answer=f"Đúng. Người từ đủ 14 đến dưới 16 tuổi chuẩn bị phạm tội tại Điều {X} phải chịu TNHS (Điều 14 khoản 3).")
                elif X not in (123, 168) and not self.quota_done("preparation", "R_age") and self.rng.random() < 0.5:
                    self.add("preparation", "R_age", f"art:{X}", facts=base | {AGE_14_16}, spec={"type": "STATE_TRUE", "event": PREP_LIABLE},
                             expect="REJECT_DIRECT_CLAIM", claim_text=R.C_PREP, evidence="chuan_bi_pham_toi", starts=[act],
                             answer=f"Sai. Người từ đủ 14 đến dưới 16 tuổi chỉ chịu TNHS về chuẩn bị phạm tội tại Điều 123, 168 "
                                    f"(Điều 14 khoản 3); Điều {X} không thuộc trường hợp này.")
                elif not self.quota_done("preparation", "S"):
                    self.add("preparation", "S", f"art:{X}", facts=base, spec={"type": "STATE_TRUE", "event": PREP_LIABLE},
                             expect="SUPPORTED", claim_text=R.C_PREP, evidence=PREP_LIABLE, starts=[act],
                             answer=f"Đúng. Chuẩn bị phạm tội tại Điều {X} thuộc danh mục Điều 14 khoản 2, nên phải chịu TNHS.")
            elif not self.quota_done("preparation", "R_unlisted"):
                self.add("preparation", "R_unlisted", f"art:{X}", facts=base, spec={"type": "STATE_TRUE", "event": PREP_LIABLE},
                         expect="REJECT_DIRECT_CLAIM", claim_text=R.C_PREP, evidence="chuan_bi_pham_toi", starts=[act],
                         answer=f"Sai. Đây là chuẩn bị phạm tội (Điều 14 khoản 1), nhưng Điều {X} không thuộc danh mục tại "
                                f"Điều 14 khoản 2 nên người chuẩn bị phạm tội này không phải chịu TNHS.")

    def articles_with_point(self, circ):
        out = []
        for X in self.kb.offense_articles():
            for k in sorted(self.kb.frames(X)):
                for r in self.kb.case_rules(X, k):
                    if [c["event_id"] for c in r["conditions"]] == [f"d{X}__cau_thanh", circ] and self.kb.is_simple_case(X, r):
                        out.append((X, k))
        self.rng.shuffle(out)
        return out

    def topo(self, facts, outcome, m):
        return any(self.kb.reachable(f, outcome, frozenset([m])) for f in facts)

    def cf_extra(self, facts, m, outcome, status):
        rt = self.topo(facts, outcome, m)
        return {"cf": {"claim_type": "INTERVENTION_NECESSITY", "intervened_event": m, "intervention_value": "FALSE",
                       "outcome_event": outcome, "factual_outcome": "TRUE",
                       "counterfactual_outcome": "FALSE" if status == "NECESSARY" else "TRUE",
                       "expected_status": status,
                       "expected_verdict": "REJECT_DIRECT_CLAIM" if status == "NECESSARY" else "SUPPORTED",
                       "topological_ablation": {"outcome_reachable_after_node_removal": rt,
                                                "agrees_with_structural": rt == (status == "NON_NECESSARY")}}}

    def fam_intervention(self):
        kb = self.kb
        for med, cause, tag in ((ORG_MEDIATOR, ORG_CAUSE, "org"), (TPNH, TPNH_CAUSE, "tpnh")):
            circ = ORG_CIRC if tag == "org" else TPNH
            for X, k in self.articles_with_point(circ):
                if self.quota_done("intervention", f"{tag}_N") and self.quota_done("intervention", f"{tag}_NN"):
                    break
                base = kb.base_facts(X, self.rng)
                if not base:
                    continue
                facts = set(base[0]) | {cause}
                ev = kb.frame_event(X, k)
                if not kb.only_frame({f: T for f in facts}, X, k):
                    continue
                if not self.quota_done("intervention", f"{tag}_N") and (self.quota_done("intervention", f"{tag}_NN") or self.rng.random() < 0.55):
                    self.add("intervention", f"{tag}_N", f"art:{X}", facts=facts, do={med: F},
                             spec={"type": "STATE_TRUE", "event": ev}, expect="REJECT_DIRECT_CLAIM",
                             claim_text=R.c_frame(kb, X, k, still=True), evidence=ev, starts=[cause],
                             answer=f"Sai. Khung khoản {k} Điều {X} chỉ được áp dụng nhờ {R.mphrase(kb, med)}; khi can thiệp "
                                    f"loại bỏ sự kiện này thì quay về khung khoản {min(kb.frames(X))}. Sự kiện trung gian là cần thiết.",
                             extra=self.cf_extra(facts, med, ev, "NECESSARY"))
                else:
                    other = kb.khoan_facts(X, k, self.rng, exclude_defining={circ, med})
                    if not other:
                        continue
                    f2 = facts | set(other[2])
                    self.add("intervention", f"{tag}_NN", f"art:{X}", facts=f2, do={med: F},
                             spec={"type": "STATE_TRUE", "event": ev}, expect="SUPPORTED",
                             claim_text=R.c_frame(kb, X, k, still=True), evidence=ev, starts=list(other[2]),
                             answer=f"Đúng. Dù không có {R.mphrase(kb, med)}, tình tiết “{R.fact(kb, other[2][0])}” vẫn làm hành vi "
                                    f"thuộc khoản {k} Điều {X}. Sự kiện trung gian không phải là cần thiết.",
                             extra=self.cf_extra(f2, med, ev, "NON_NECESSARY"))
        for X, k in self.offense_slots():  # loại tội là trung gian giữa khung và thời hiệu
            if self.quota_done("intervention", "class_N"):
                break
            if X in NO_LIMIT_ARTS or X in (353, 354):
                continue
            got = self.facts_for(X, k)
            if not got:
                continue
            facts, r, d = got
            C = kb.crime_class(X, k)
            f2 = set(facts) | {f"da_qua_{YEARS[C]}_nam_ke_tu_ngay_thuc_hien_toi_pham"}
            self.add("intervention", "class_N", f"art:{X}", facts=f2, do={CLASS_EVENT[C]: F},
                     spec={"type": "STATE_TRUE", "event": EXPIRED}, expect="REJECT_DIRECT_CLAIM",
                     claim_text="Người này vẫn không bị truy cứu trách nhiệm hình sự vì đã hết thời hiệu.", evidence=EXPIRED,
                     starts=d, answer=f"Sai. Thời hiệu {YEARS[C]:02d} năm được xác định từ việc hành vi là {R.CLASS_VI[C]} "
                                       f"(Điều 9, 27); khi can thiệp loại bỏ sự kiện này thì không còn căn cứ xác định thời hiệu.",
                     extra=self.cf_extra(f2, CLASS_EVENT[C], EXPIRED, "NECESSARY"))
        for X in [x for x in DIEU14_K2 if f"d{x}__chuan_bi" in kb.events]:
            if self.quota_done("intervention", "prep_N"):
                break
            facts = {PREP_ACT, f"muc_dich_thuc_hien_toi_pham_dieu_{X}"}
            self.add("intervention", "prep_N", f"art:{X}", facts=facts, do={"chuan_bi_pham_toi": F},
                     spec={"type": "STATE_TRUE", "event": PREP_LIABLE}, expect="REJECT_DIRECT_CLAIM",
                     claim_text=R.C_PREP_STILL, evidence=PREP_LIABLE, starts=[PREP_ACT],
                     answer=f"Sai. Trách nhiệm hình sự ở đây phát sinh vì hành vi được xác định là chuẩn bị phạm tội "
                            f"(Điều 14 khoản 1, 2); khi loại bỏ sự kiện trung gian này thì không còn căn cứ.",
                     extra=self.cf_extra(facts, "chuan_bi_pham_toi", PREP_LIABLE, "NECESSARY"))
        for A, B, C, _, _ in self.general_chains():
            if self.quota_done("intervention", "chain_N") and self.quota_done("intervention", "chain_NN"):
                break
            facts = {A}
            if not self.quota_done("intervention", "chain_NN") and (self.quota_done("intervention", "chain_N") or self.rng.random() < 0.5):
                alts = [r["conditions"][0]["event_id"] for r in kb.by_effect.get(C, ())
                        if len(r["conditions"]) == 1 and not r["exceptions"]
                        and r["conditions"][0]["event_id"] not in (A, B)
                        and r["conditions"][0]["event_id"] not in kb.by_effect and R.good_name(kb, r["conditions"][0]["event_id"])]
                if alts:
                    facts = {A, self.rng.choice(sorted(alts))}
            st = kb.st({f: T for f in facts}, C, {B: F})
            status = "NECESSARY" if st != "TRUE" else "NON_NECESSARY"
            v = "chain_N" if status == "NECESSARY" else "chain_NN"
            if self.quota_done("intervention", v):
                continue
            self.add("intervention", v, f"chain:{A}>{C}", facts=facts, do={B: F},
                     spec={"type": "STATE_TRUE", "event": C}, expect="REJECT_DIRECT_CLAIM" if status == "NECESSARY" else "SUPPORTED",
                     claim_text=R.c_consequence(kb, C, still=True), evidence=C, starts=[A],
                     answer=("Sai. Hệ quả này chỉ được suy ra qua sự kiện trung gian “" + R.lf(R.name(kb, B)) + "”; "
                             "khi can thiệp loại bỏ sự kiện đó thì hệ quả không còn.") if status == "NECESSARY" else
                            ("Đúng. Hệ quả vẫn được suy ra từ một căn cứ khác trong tình huống, không cần sự kiện “"
                             + R.lf(R.name(kb, B)) + "”."),
                     extra=self.cf_extra(facts, B, C, status))

    # ============================================================ họ câu hỏi nhiều nhánh
    def case_variants(self, X, k, exclude_defining=()):
        """Các cách khác nhau làm khoản k Điều X được áp dụng: [(dữ kiện, quy tắc, tình tiết xác định)].

        Mỗi phần tử dùng một quy tắc khoản khác nhau, có đúng một tình tiết xác định không nêu số đo.
        """
        out, seen = [], set()
        for r in self.kb.case_rules(X, k):
            if not self.kb.is_simple_case(X, r):
                continue
            d = self.kb.defining(X, r)
            if len(d) != 1 or d[0] in seen or d[0] in exclude_defining or d[0] in self.kb.by_effect:
                continue
            if not R.good_name(self.kb, d[0]):
                continue
            kf = self.kb.khoan_facts(X, k, self.rng, prefer=lambda rr, rid=r["rule_id"]: rr["rule_id"] == rid)
            if not kf or kf[1]["rule_id"] != r["rule_id"]:
                continue
            seen.add(d[0])
            out.append((set(kf[0]), r, d))
        return out

    def fam_convergence(self):
        """Hội tụ: hai tình tiết độc lập cùng làm khoản k được áp dụng; can thiệp lên một hoặc cả hai."""
        for X, k in self.offense_slots(aggravated=True):
            if self.quota_done("convergence", "S_remove_one") and self.quota_done("convergence", "R_remove_both"):
                return
            variants = self.case_variants(X, k)
            if len(variants) < 2:
                continue
            (f1, _, d1), (f2, _, d2) = self.rng.sample(variants, 2)
            facts = f1 | f2
            if not self.kb.only_frame({f: T for f in facts}, X, k):
                continue
            tt = f"d{X}__k{k}_tinh_tiet"
            ev = self.kb.frame_event(X, k)
            k0 = min(self.kb.frames(X))
            # can thiệp lên tình tiết (biến ngoại sinh) chứ không lên "thuộc khoản k": đó mới là hội tụ
            if not self.quota_done("convergence", "S_remove_one") and \
                    (self.quota_done("convergence", "R_remove_both") or self.rng.random() < 0.6):
                gone, kept = (d1[0], d2[0]) if self.rng.random() < 0.5 else (d2[0], d1[0])
                self.add("convergence", "S_remove_one", f"art:{X}", facts=facts, do={gone: F},
                         spec={"type": "STATE_TRUE", "event": ev}, expect="SUPPORTED",
                         claim_text=R.c_frame(self.kb, X, k, still=True), evidence=ev, starts=[kept],
                         answer=f"Đúng. Hai tình tiết “{R.fact(self.kb, d1[0])}” và “{R.fact(self.kb, d2[0])}” đều độc lập làm "
                                f"hành vi thuộc khoản {k} Điều {X}. Bỏ tình tiết “{R.fact(self.kb, gone)}” thì tình tiết còn lại "
                                f"vẫn đủ để áp dụng khung khoản {k} ({R.ptext(self.kb, X, k)}).",
                         extra=self.cf_extra(facts, gone, ev, "NON_NECESSARY"))
            else:
                do = {d1[0]: F, d2[0]: F}
                self.add("convergence", "R_remove_both", f"art:{X}", facts=facts, do=do,
                         spec={"type": "STATE_TRUE", "event": ev}, expect="REJECT_DIRECT_CLAIM",
                         claim_text=R.c_frame(self.kb, X, k, still=True), evidence=ev, starts=list(d1),
                         answer=f"Sai. Khoản {k} Điều {X} được áp dụng nhờ hai tình tiết “{R.fact(self.kb, d1[0])}” và "
                                f"“{R.fact(self.kb, d2[0])}”. Khi không có cả hai, hành vi chỉ còn thuộc khoản {k0} "
                                f"({R.ptext(self.kb, X, k0)}).",
                         extra={"cf": {"claim_type": "INTERVENTION_JOINT_NECESSITY", "intervened_events": sorted(do),
                                       "intervention_value": "FALSE", "outcome_event": ev, "factual_outcome": "TRUE",
                                       "counterfactual_outcome": "FALSE", "expected_status": "JOINTLY_NECESSARY",
                                       "expected_verdict": "REJECT_DIRECT_CLAIM",
                                       "topological_ablation": {
                                           "outcome_reachable_after_node_removal":
                                               any(self.kb.reachable(f, ev, frozenset(do)) for f in facts),
                                           "single_removal_reachable": {m: self.topo(facts, ev, m) for m in sorted(do)}}}})

    def fam_competing(self):
        """Nhánh cạnh tranh: tình tiết của hai khoản cùng có; khoản nặng hơn chặn khoản nhẹ (ngoại lệ)."""
        for X in self.kb.offense_articles():
            if all(self.quota_done("competing", v) for v in ("R_lower", "open", "S_switch", "R_switch")):
                return
            fr = sorted(self.kb.frames(X))
            special = [k for k in fr[1:] if self.kb.crime_class(X, k) and R.ptext(self.kb, X, k)]
            if len(special) < 2:
                continue
            lo, hi = sorted(self.rng.sample(special, 2))
            v_lo, v_hi = self.case_variants(X, lo), self.case_variants(X, hi)
            if not v_lo or not v_hi:
                continue
            (f_lo, _, d_lo), (f_hi, _, d_hi) = self.rng.choice(v_lo), self.rng.choice(v_hi)
            facts = f_lo | f_hi
            if not self.kb.only_frame({f: T for f in facts}, X, hi):
                continue
            ev_lo, ev_hi = self.kb.frame_event(X, lo), self.kb.frame_event(X, hi)
            both = f"“{R.fact(self.kb, d_lo[0])}” (khoản {lo}) và “{R.fact(self.kb, d_hi[0])}” (khoản {hi})"
            order = ["R_lower", "open", "S_switch", "R_switch"]
            self.rng.shuffle(order)
            for v in order:
                if self.quota_done("competing", v):
                    continue
                if v == "R_lower":
                    ok = self.add("competing", "R_lower", f"art:{X}", facts=facts,
                                  spec={"type": "STATE_TRUE", "event": ev_lo}, expect="REJECT_DIRECT_CLAIM",
                                  claim_text=R.c_frame(self.kb, X, lo), evidence=ev_hi, starts=d_hi,
                                  answer=f"Sai. Tình huống có cả {both}. Khung khoản {hi} nặng hơn nên được áp dụng "
                                         f"({R.ptext(self.kb, X, hi)}); khung khoản {lo} bị loại trừ.")
                elif v == "open":
                    ok = self.add("competing", "open", f"art:{X}", facts=facts, spec={"type": "OPEN", "event": ev_hi},
                                  expect="SUPPORTED", ask_text=R.Q_FRAME, evidence=ev_hi, starts=d_hi,
                                  answer=f"Người này bị xử lý theo khung khoản {hi} Điều {X} ({R.ptext(self.kb, X, hi)}). "
                                         f"Tình huống có cả {both}; khung nặng hơn được áp dụng.")
                elif v == "S_switch":
                    # bỏ tình tiết khoản nặng: nhánh bị chặn trước đó (khoản nhẹ) được kích hoạt lại
                    ok = self.add("competing", "S_switch", f"art:{X}", facts=facts, do={d_hi[0]: F},
                                  spec={"type": "STATE_TRUE", "event": ev_lo}, expect="SUPPORTED",
                                  claim_text=R.c_frame(self.kb, X, lo), evidence=ev_lo, starts=d_lo,
                                  evidence_world="counterfactual",
                                  answer=f"Đúng. Không còn tình tiết “{R.fact(self.kb, d_hi[0])}” thì khung khoản {hi} không còn "
                                         f"được áp dụng; tình tiết “{R.fact(self.kb, d_lo[0])}” làm khung khoản {lo} "
                                         f"({R.ptext(self.kb, X, lo)}) được áp dụng trở lại.",
                                  extra={"cf": {"claim_type": "INTERVENTION_REACTIVATION", "intervened_event": d_hi[0],
                                                "intervention_value": "FALSE", "outcome_event": ev_lo,
                                                "factual_outcome": "FALSE", "counterfactual_outcome": "TRUE",
                                                "expected_status": "REACTIVATED", "expected_verdict": "SUPPORTED",
                                                "topological_ablation": {
                                                    "note": "phép xóa nút không biểu diễn được ngoại lệ, nên không suy ra "
                                                            "được việc khung nhẹ được kích hoạt lại"}}})
                else:
                    ok = self.add("competing", "R_switch", f"art:{X}", facts=facts, do={d_hi[0]: F},
                                  spec={"type": "STATE_TRUE", "event": ev_hi}, expect="REJECT_DIRECT_CLAIM",
                                  claim_text=R.c_frame(self.kb, X, hi, still=True), evidence=ev_hi, starts=d_hi,
                                  answer=f"Sai. Khung khoản {hi} chỉ được áp dụng nhờ tình tiết “{R.fact(self.kb, d_hi[0])}”. "
                                         f"Khi không có tình tiết này thì áp dụng khung khoản {lo} ({R.ptext(self.kb, X, lo)}).",
                                  extra=self.cf_extra(facts, d_hi[0], ev_hi, "NECESSARY"))
                if ok:
                    break

    def fam_multi_consequence(self):
        """Một tình huống, hai hệ quả theo hai nhánh: khung hình phạt và thời hiệu."""
        for X, k in self.offense_slots(aggravated=True):
            if self.quota_done("multi_consequence", "S") and self.quota_done("multi_consequence", "R_limit"):
                return
            if X in NO_LIMIT_ARTS or X in (353, 354):
                continue
            got = self.facts_for(X, k)
            if not got:
                continue
            facts, r, d = got
            C = self.kb.crime_class(X, k)
            n = YEARS[C]
            ev = self.kb.frame_event(X, k)
            th = f"thoi_hieu_truy_cuu_{n}_nam"
            if not self.quota_done("multi_consequence", "S"):
                self.add("multi_consequence", "S", f"art:{X}", facts=facts,
                         spec={"type": "ALL_TRUE", "events": [ev, th]}, expect="SUPPORTED",
                         claim_text=R.c_frame_limit(self.kb, X, k, n), evidence=th, starts=d, cite=[9, 27],
                         answer=f"Đúng. Người này bị xử lý theo khung khoản {k} Điều {X} ({R.ptext(self.kb, X, k)}); "
                                f"đây là {R.CLASS_VI[C]} (Điều 9) nên thời hiệu là {n:02d} năm (Điều 27).")
            else:
                wrong = self.rng.choice([m for m in sorted(set(YEARS.values())) if m != n])
                self.add("multi_consequence", "R_limit", f"art:{X}", facts=facts,
                         spec={"type": "ALL_TRUE", "events": [ev, f"thoi_hieu_truy_cuu_{wrong}_nam"]},
                         expect="REJECT_DIRECT_CLAIM", claim_text=R.c_frame_limit(self.kb, X, k, wrong), evidence=th,
                         starts=d, cite=[9, 27],
                         answer=f"Sai một phần. Khung hình phạt đúng là khoản {k} Điều {X}, nhưng đây là {R.CLASS_VI[C]} "
                                f"(Điều 9) nên thời hiệu là {n:02d} năm, không phải {wrong:02d} năm (Điều 27).")

    def general_chains(self):
        """Chuỗi A -> B -> C của các quy tắc một điều kiện ở phần chung (A là dữ kiện gốc)."""
        if hasattr(self, "_chains"):
            return self._chains
        kb, out = self.kb, []
        legal = lambda r: "FACT_ENTAILMENT" not in r["metadata"]["transform_tags"]  # noqa: E731
        for r1 in kb.rules:
            if int(r1["article_id"]) > 89 or len(r1["conditions"]) != 1 or r1["exceptions"] or not legal(r1):
                continue
            A, B = r1["conditions"][0]["event_id"], r1["effect"]["event_id"]
            if A in kb.by_effect or not R.good_name(kb, A) or not R.good_name(kb, B):
                continue
            for r2 in kb.by_cond.get(B, ()):
                if int(r2["article_id"]) > 89 or len(r2["conditions"]) != 1 or r2["exceptions"] or not legal(r2):
                    continue
                C = r2["effect"]["event_id"]
                if C in (A, B) or not R.good_name(kb, C):
                    continue
                out.append((A, B, C, r1["rule_id"], r2["rule_id"]))
        self.rng.shuffle(out)
        self._chains = out
        return out

    def fam_direct_and_bridge(self):
        kb = self.kb
        for A, B, C, r1, r2 in self.general_chains():
            if self.quota_done("direct_edge", "R") and self.quota_done("bridge_event", "S"):
                break
            direct = any([c["event_id"] for c in r["conditions"]] == [A] for r in kb.by_effect.get(C, ()))
            if kb.st({A: T}, C) != "TRUE" or direct:
                continue
            others = [b for b in kb.out.get(A, ()) if C in kb.out.get(b, ())]
            want_bridge = not self.quota_done("bridge_event", "S") and others == [B] and \
                (self.quota_done("direct_edge", "R") or self.rng.random() < 0.5)
            if want_bridge:
                self.add("bridge_event", "S", f"chain:{A}>{C}", facts={A}, spec={"type": "OPEN", "event": B},
                         expect="SUPPORTED", ask_text=R.q_bridge(kb, C), evidence=C, starts=[A],
                         answer=f"Sự kiện trung gian là “{R.lf(R.name(kb, B))}”. Chuỗi: {R.lf(R.name(kb, A))} → "
                                f"{R.lf(R.name(kb, B))} → {R.lf(R.name(kb, C))}.")
                continue
            if not self.quota_done("direct_edge", "R"):
                self.add("direct_edge", "R", f"chain:{A}>{C}", facts={A}, spec={"type": "DIRECT_RULE", "source": A, "event": C},
                         expect="REJECT_DIRECT_CLAIM", claim_text=R.c_direct(kb, A, C), evidence=C, starts=[A],
                         answer=f"Sai. Không có quy tắc nối trực tiếp hai sự kiện này; hệ quả chỉ được suy ra qua sự kiện "
                                f"trung gian “{R.lf(R.name(kb, B))}”.",
                         extra={"cf": {"claim_type": "DIRECT_CAUSAL_EDGE", "expected_direct_edge_exists": False,
                                       "expected_indirect_path_exists": True, "expected_verdict": "REJECT_DIRECT_CLAIM"}})
        singles = [r for r in kb.rules if int(r["article_id"]) <= 89 and len(r["conditions"]) == 1 and not r["exceptions"]
                   and "FACT_ENTAILMENT" not in r["metadata"]["transform_tags"]
                   and r["conditions"][0]["event_id"] not in kb.by_effect and "LEGACY" in r["metadata"]["transform_tags"]]
        self.rng.shuffle(singles)
        for r in singles:
            if self.quota_done("direct_edge", "S"):
                break
            A, C = r["conditions"][0]["event_id"], r["effect"]["event_id"]
            if not (R.good_name(kb, A) and R.good_name(kb, C)):
                continue
            self.add("direct_edge", "S", f"chain:{A}>{C}", facts={A}, spec={"type": "DIRECT_RULE", "source": A, "event": C},
                     expect="SUPPORTED", claim_text=R.c_direct(kb, A, C), evidence=C, starts=[A],
                     answer=f"Đúng. Điều {r['article_id']} có quy tắc nối trực tiếp ‘{R.lf(R.name(kb, A))}’ với "
                            f"‘{R.lf(R.name(kb, C))}’.",
                     extra={"cf": {"claim_type": "DIRECT_CAUSAL_EDGE", "expected_direct_edge_exists": True,
                                   "expected_indirect_path_exists": False, "expected_verdict": "SUPPORTED"}})

    def fam_modality(self):
        kb = self.kb
        cands = []
        for base in R.MODAL_PHRASE:
            poss = base + "__co_the"
            dec_rules = [r for r in kb.by_effect.get(base, ()) if any(c["event_id"] == poss for c in r["conditions"])]
            if not dec_rules:
                continue
            dec = [c["event_id"] for c in dec_rules[0]["conditions"] if c["event_id"] != poss]
            for r in kb.by_effect.get(poss, ()):
                cs = [c["event_id"] for c in r["conditions"]]
                if all(c not in kb.by_effect for c in cs) and all(R.good_name(kb, c) for c in cs) and not r["exceptions"]:
                    cands.append((base, r, dec))
        self.rng.shuffle(cands)
        for base, r, dec in cands:
            if all(self.quota_done("modality", v) for v in ("S", "U", "S_decided", "R_missing")):
                return
            poss = base + "__co_the"
            cs = [c["event_id"] for c in r["conditions"]]
            cl = f"rule:{r['rule_id']}"
            art = r["article_id"]
            order = ["R_missing", "U", "S_decided", "S"] if len(cs) > 1 else ["U", "S_decided", "S"]
            self.rng.shuffle(order)
            made = 0
            for v in order:
                if made >= 2:
                    break
                if self.quota_done("modality", v):
                    continue
                if v == "S":
                    ok = self.add("modality", "S", cl, cap=2, facts=cs, spec={"type": "STATE_TRUE", "event": poss}, expect="SUPPORTED",
                                  claim_text=R.c_modal(base, True), evidence=poss, starts=cs,
                                  answer=f"Đúng. Các điều kiện của Điều {art} đều thỏa nên người này có thể được "
                                         f"{R.MODAL_PHRASE[base]}; đây là khả năng, việc áp dụng do cơ quan có thẩm quyền quyết định.")
                elif v == "U":
                    ok = self.add("modality", "U", cl, cap=2, facts=cs, unknown=dec, spec={"type": "STATE_TRUE", "event": base},
                                  expect="UNCERTAIN", claim_text=R.c_modal(base, False), evidence=base, starts=cs,
                                  answer=f"Chưa đủ căn cứ để kết luận. Điều {art} chỉ quy định người này có thể được "
                                         f"{R.MODAL_PHRASE[base]}; kết quả còn phụ thuộc quyết định của cơ quan có thẩm quyền.")
                elif v == "S_decided":
                    ok = self.add("modality", "S_decided", cl, cap=2, facts=list(cs) + dec, spec={"type": "STATE_TRUE", "event": base},
                                  expect="SUPPORTED", claim_text=R.c_modal(base, False), evidence=base, starts=cs,
                                  answer=f"Đúng. Người này thuộc trường hợp có thể được {R.MODAL_PHRASE[base]} (Điều {art}) "
                                         f"và đã có quyết định của cơ quan có thẩm quyền.")
                else:
                    drop = self.rng.choice(cs)
                    rest = [c for c in cs if c != drop]
                    ok = self.add("modality", "R_missing", cl, cap=2, facts=rest, spec={"type": "STATE_TRUE", "event": poss},
                                  expect="REJECT_DIRECT_CLAIM", claim_text=R.c_modal(base, True), evidence=None,
                                  starts=rest, cite=[art],
                                  answer=f"Sai. Điều {art} đòi hỏi đồng thời các điều kiện, trong đó có “{R.fact(kb, drop)}”; "
                                         f"tình huống thiếu điều kiện này.", notes=f"missing_condition={drop}")
                made += bool(ok)

    # ------------------------------------------------------------- quota
    def quota_done(self, fam, var):
        return sum(1 for it in self.items if it["question_type"] == fam and it["variant"] == var) >= QUOTA[(fam, var)]

    def run(self):
        t = time.time()
        for f in (self.fam_intervention, self.fam_convergence, self.fam_competing, self.fam_multi_consequence,
                  self.fam_age, self.fam_penalty_option, self.fam_limitation, self.fam_class, self.fam_frame,
                  self.fam_preparation, self.fam_modality, self.fam_direct_and_bridge):
            n0 = len(self.items)
            f()
            print(f"{f.__name__:24s} +{len(self.items) - n0:4d} câu  (tổng {len(self.items)}, {self.kb.n_infer} lần suy luận, "
                  f"{time.time() - t:.0f}s)", flush=True)


def leakage(kb, it) -> float:
    """Tỉ lệ sự kiện trung gian của đường chuẩn (không phải dữ kiện, dữ kiện chưa biết hay sự kiện bị can thiệp)
    có tên xuất hiện nguyên văn trong câu hỏi."""
    chain = [e["event_id"] for e in it["supporting_event_chain"]]
    spec = it["evaluation"]["gold_spec"]
    given = set(spec["facts"]) | set(spec["unknown"]) | set(spec["do"])
    inner = [e for e in chain[1:-1] if e not in given]
    if not inner:
        return 0.0
    q = R.norm(it["question"])
    return sum(1 for e in inner if len(R.name(kb, e)) > 12 and R.norm(R.name(kb, e)) in q) / len(inner)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cap-family-article", type=int, default=1)
    ap.add_argument("--cap-article", type=int, default=3)
    ap.add_argument("--dev-ratio", type=float, default=0.3)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--scale", type=float, default=1.0, help="Nhân hệ số cho mọi quota (chạy thử nhanh)")
    args = ap.parse_args()
    if args.scale != 1.0:
        for key in QUOTA:
            QUOTA[key] = max(1, round(QUOTA[key] * args.scale))
    kb = KB()
    g = Gen(kb, args.seed, args.cap_family_article, args.cap_article)
    g.run()
    for it in g.items:
        h = int(hashlib.sha256(it["cluster_id"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        it["split"] = "dev" if h < args.dev_ratio else "test"
        it["evaluation"]["leakage_inner_event_names"] = round(leakage(kb, it), 3)
    C = collections.Counter
    meta = {
        "name": "BLHS Multi-hop Legal Reasoning Benchmark v2", "version": VERSION, "language": "vi",
        "source_rules": "data/v2/blhs_rules_v2.json", "generator": "tools/benchmark_v2/generate.py", "seed": args.seed,
        "total_questions": len(g.items),
        "label_semantics": {"SUPPORTED": "nhận định đúng theo bộ quy tắc (hoặc câu hỏi mở có đáp án)",
                            "REJECT_DIRECT_CLAIM": "nhận định bị bác bỏ theo bộ quy tắc (giữ tên nhãn cũ để tương thích Bước 7, 10, 11)",
                            "UNCERTAIN": "kết luận phụ thuộc vào dữ kiện được nêu là chưa xác định"},
        "distribution": {"question_type": dict(C(it["question_type"] for it in g.items)),
                         "variant": {f"{a}/{b}": n for (a, b), n in C((it["question_type"], it["variant"]) for it in g.items).items()},
                         "label": dict(C(it["expected_label"] for it in g.items)),
                         "split": dict(C(it["split"] for it in g.items)),
                         "difficulty": dict(C(it["difficulty"] for it in g.items)),
                         "hops": dict(sorted(C(it["hop_count"] for it in g.items).items()))},
        "clusters": len({it["cluster_id"] for it in g.items}),
        "max_questions_per_cluster": max(C(it["cluster_id"] for it in g.items).values()),
        "articles_covered": len({a for it in g.items for a in it["supporting_article_ids"]}),
        "cross_article_questions": sum(1 for it in g.items if it["evaluation"]["difficulty"]["articles_on_path"] >= 2),
        "mean_inner_event_name_leakage": round(sum(it["evaluation"]["leakage_inner_event_names"] for it in g.items) / len(g.items), 4),
        "quota": {f"{a}/{b}": n for (a, b), n in QUOTA.items()},
        "skips": dict(g.skips.most_common()),
        "construction_notes": [
            "Nhãn tính bằng LegalSCM trên bộ quy tắc v2 (không dùng tính đạt được tô-pô).",
            "Tình huống chỉ nêu dữ kiện gốc; sự kiện trung gian không được nêu trong câu hỏi.",
            "Câu hỏi can thiệp ghi kèm kết luận của phép xóa nút tô-pô (counterfactual_verification_target.topological_ablation).",
            "Câu hỏi được sinh bằng mẫu câu; chưa được người có chuyên môn rà soát và chưa diễn đạt lại bằng LLM.",
            "Benchmark vẫn sinh từ cùng bộ quy tắc mà hệ thống dùng, nên chủ yếu đo tính hợp lệ nội tại.",
        ],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": meta, "questions": g.items}
    (args.out_dir / "blhs_benchmark_v2.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    for sp in ("dev", "test"):
        sub = {"metadata": {**meta, "split": sp, "total_questions": sum(it["split"] == sp for it in g.items)},
               "questions": [it for it in g.items if it["split"] == sp]}
        (args.out_dir / f"blhs_benchmark_v2_{sp}.json").write_text(json.dumps(sub, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("total_questions", "distribution", "clusters", "max_questions_per_cluster",
                                            "articles_covered", "cross_article_questions", "mean_inner_event_name_leakage")},
                     ensure_ascii=False, indent=1))
    print("skips:", dict(g.skips.most_common(12)))


if __name__ == "__main__":
    main()
