#!/usr/bin/env python3
"""Chạy thử Bước 2 → 3 → 4 của v2 trên máy không có faiss/sentence-transformers.

faiss và SentenceTransformer được thay bằng bản giả: chỉ số tích vô hướng bằng numpy và bộ mã hóa
TF-IDF băm (hashing) theo từ và cặp từ. Đây KHÔNG phải BGE-M3; số liệu chỉ dùng để kiểm tra đường
chạy của mã và so sánh tương đối (ví dụ bật/tắt conjunction-aware), không đưa vào luận văn.

Các bước:
  1. Bước 2 (đúng mã của 2_build_causal_memory.py) dựng bộ nhớ RULE + EVENT từ
     data/v2/blhs_rules_v2_flat.json và graph v2, kiểm tra với graph, ghi CSV/index/npy vào thư mục tạm.
  2. Bước 3 truy xuất cho từng câu hỏi, với conjunction_aware tắt và bật.
  3. Bước 4 (query_grounded) và cổng commit của Bước 10 chạy trên kết quả của Bước 3.

Chạy: .venv-v2/bin/python -u tools/experiments_v2/lexical_proxy_pipeline.py [--split dev] [--limit N]
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import re
import sys
import tempfile
import time
import types
import unicodedata
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FLAT = ROOT / "data/v2/blhs_rules_v2_flat.json"
RULES = ROOT / "data/v2/blhs_rules_v2.json"
GRAPH = ROOT / "data/v2/legal_causal_knowledge_graph_v2.graphml"
BENCH = ROOT / "data/v2/benchmark/blhs_benchmark_v2.json"
DIM = 2048
STOP = {"của", "và", "là", "được", "cho", "trong", "khi", "nếu", "thì", "một", "các", "có", "với",
        "theo", "này", "đó", "những", "về", "để", "mà", "hoặc", "hay", "đã", "việc", "người"}


# ----------------------------------------------------------------------------
# Bản giả của faiss và sentence_transformers
# ----------------------------------------------------------------------------

class _FlatIP:
    def __init__(self, d: int) -> None:
        self.d = d
        self._x = np.zeros((0, d), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        return len(self._x)

    def add(self, x) -> None:
        self._x = np.vstack([self._x, np.asarray(x, dtype=np.float32)])

    def search(self, q, k):
        scores = np.asarray(q, dtype=np.float32) @ self._x.T
        order = np.argsort(-scores, axis=1)[:, :k]
        return np.take_along_axis(scores, order, axis=1), order


def _write_index(index: _FlatIP, path: str) -> None:
    with open(path, "wb") as file:
        np.save(file, index._x)


def _read_index(path: str) -> _FlatIP:
    with open(path, "rb") as file:
        matrix = np.load(file)
    index = _FlatIP(matrix.shape[1])
    index.add(matrix)
    return index


def _tokens(text: str) -> list[str]:
    words = [w for w in re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).lower()) if w not in STOP]
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def _bucket(token: str) -> tuple[int, float]:
    digest = hashlib.md5(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % DIM, (1.0 if digest[4] & 1 else -1.0)


class _HashingTfidf:
    idf: dict[str, float] = {}

    def __init__(self, name: str, *args, **kwargs) -> None:
        self.name = name

    @classmethod
    def fit(cls, texts: list[str]) -> None:
        df = collections.Counter(token for text in texts for token in set(_tokens(text)))
        n = len(texts)
        cls.idf = {token: math.log((1 + n) / (1 + count)) + 1.0 for token, count in df.items()}

    def encode(self, texts, **_):
        default = math.log(1 + max(1, len(self.idf))) + 1.0
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for token, tf in collections.Counter(_tokens(text)).items():
                index, sign = _bucket(token)
                out[row, index] += sign * (1.0 + math.log(tf)) * self.idf.get(token, default)
            norm = float(np.linalg.norm(out[row]))
            if norm:
                out[row] /= norm
        return out


def install_stubs() -> None:
    faiss = types.ModuleType("faiss")
    faiss.IndexFlatIP = _FlatIP
    faiss.Index = _FlatIP
    faiss.write_index = _write_index
    faiss.read_index = _read_index
    sys.modules["faiss"] = faiss
    st = types.ModuleType("sentence_transformers")
    st.SentenceTransformer = _HashingTfidf
    sys.modules["sentence_transformers"] = st


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------------

def build_memory(step2, out_dir: Path) -> dict:
    with contextlib.redirect_stdout(io.StringIO()) as log:
        df = step2.load_dataframe(str(FLAT))
        step2.validate_dataframe(df)
        rule_df = step2.build_rule_memory_dataframe(df)
        graph = step2.load_graph(str(GRAPH))
        event_df = step2.build_event_memory_dataframe(graph)
        memory_df = step2.combine_memory_dataframes(rule_df=rule_df, event_df=event_df)
        step2.validate_memory_against_graph(memory_df=memory_df, graph=graph)
    texts = memory_df["embedding_text"].fillna("").tolist()
    _HashingTfidf.fit(texts)
    paths = {name: str(out_dir / name) for name in ("memory.csv", "memory.index", "embeddings.npy")}
    with contextlib.redirect_stdout(io.StringIO()):
        index, embeddings = step2.build_faiss_index(memory_df=memory_df, model_name="hashing-tfidf", batch_size=64)
        step2.save_outputs(memory_df=memory_df, index=index, embeddings=embeddings,
                           memory_output_path=paths["memory.csv"], index_output_path=paths["memory.index"],
                           embeddings_output_path=paths["embeddings.npy"])
        step2.verify_outputs(memory_output_path=paths["memory.csv"], index_output_path=paths["memory.index"],
                             embeddings_output_path=paths["embeddings.npy"])
    lengths = sorted(len(t) for t in texts)
    by_type = memory_df["memory_type"].value_counts().to_dict()
    report = {
        "rows": len(memory_df), "by_type": by_type,
        "bridge_events": int(memory_df["is_bridge_event"].fillna(False).sum()),
        "embedding_text_chars": {"p50": lengths[len(lengths) // 2], "p95": lengths[int(len(lengths) * 0.95)],
                                 "max": lengths[-1]},
        "skipped_rule_rows": next((line for line in log.getvalue().splitlines() if line.startswith("Skipped")), ""),
    }
    return {**paths, "report": report}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("all", "dev", "test"), default="dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-hops", type=int, default=2)
    parser.add_argument("--output", default=str(ROOT / "data_quality" / "lexical_proxy_pipeline.json"))
    args = parser.parse_args()

    install_stubs()
    started = time.time()
    step2 = load_module("step2_proxy", ROOT / "2_build_causal_memory.py")
    step3 = load_module("step3_proxy", ROOT / "3_multi_hop_causal_retriever.py")
    step4 = load_module("step4_proxy", ROOT / "4_counterfactual_verification.py")
    step10 = load_module("step10_proxy", ROOT / "10_generate_system_baselines.py")

    questions = json.loads(BENCH.read_text(encoding="utf-8"))["questions"]
    if args.split != "all":
        keep = {q["id"] for q in json.loads(BENCH.with_name(f"blhs_benchmark_v2_{args.split}.json")
                                            .read_text(encoding="utf-8"))["questions"]}
        questions = [q for q in questions if q["id"] in keep]
    if args.limit:
        questions = questions[: args.limit]

    with tempfile.TemporaryDirectory() as tmp:
        memory = build_memory(step2, Path(tmp))
        print("Bước 2:", json.dumps(memory["report"], ensure_ascii=False), f"({time.time() - started:.0f}s)", flush=True)
        with contextlib.redirect_stdout(io.StringIO()):
            store3 = step3.CausalResourceStore(graph_path=str(GRAPH), memory_path=memory["memory.csv"],
                                               index_path=memory["memory.index"],
                                               embeddings_path=memory["embeddings.npy"], model_name="hashing-tfidf")
        retriever = step3.MultiHopCausalRetriever(store3)
        first = Path(tmp) / "retrieval_0.json"
        first.write_text(json.dumps({"query": "x", "causal_paths": [], "evidence": []}), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            store4 = step4.CounterfactualResourceStore(graph_path=str(GRAPH), memory_path=memory["memory.csv"],
                                                       retrieval_result_path=str(first), rules_path=str(RULES),
                                                       enable_semantic_mapping=False)
        pipeline = step4.CounterfactualVerificationPipeline(store4)
        print(f"Nạp Bước 3/4: {time.time() - started:.0f}s", flush=True)

        def verify(retrieval: dict) -> dict:
            store4.retrieval_result = retrieval
            with contextlib.redirect_stdout(io.StringIO()):
                store4._validate_retrieval_result()
                result = pipeline.run(counterfactual_mode="structural_scm", max_cf_hops=3, max_cf_paths=30,
                                      verified_top_k=10, keep_threshold=0.52, reject_threshold=0.34,
                                      allow_primary_path_switch=False, factual_context_mode="query_grounded")
            verification = step4.json_serializable(asdict(result))
            paths = retrieval.get("causal_paths") or []
            guard = step10.detect_scm_guard(
                verification, allow_fallback=False, allow_context_rerank=False,
                valid_path_ids=[i for i, p in enumerate(paths) if isinstance(p, dict)],
                commit_threshold=step10.DEFAULT_SCM_COMMIT_THRESHOLD,
                grounding_threshold=step10.DEFAULT_SCM_GROUNDING_THRESHOLD,
            )
            return {"status": guard["status"], "committed": bool(guard["verifier_commit"]),
                    "decision": guard["effective_decision"],
                    "anchor": (verification.get("query_analysis") or {}).get("claim_anchor_level", "")}

        rows = []
        for index, q in enumerate(questions):
            gold = [e["event_id"] for e in q["supporting_event_chain"]]
            gold_articles = {a for a in q.get("supporting_article_ids") or []}
            row = {"id": q["id"], "question_type": q["question_type"], "variant": q["variant"],
                   "expected_label": q["expected_label"]}
            for flag in (False, True):
                with contextlib.redirect_stdout(io.StringIO()):
                    result = retriever.retrieve(
                        q["question"], event_top_k=8, direct_rule_top_k=8, semantic_pool_size=100,
                        max_hops=args.max_hops, max_paths_per_event=30, max_candidate_rules=200, final_top_k=12,
                        min_event_score=0.0, min_rule_score=0.0, direction="both", conjunction_aware=flag,
                    )
                retrieval = json.loads(json.dumps(asdict(result), ensure_ascii=False, default=str))
                paths = retrieval["causal_paths"]
                p0 = paths[0] if paths else {}
                p0_events = {step3.event_id_from_node(store3.graph, n) for n in p0.get("event_nodes", [])}
                p0_articles = {a for s in p0.get("steps", []) for a in s.get("article_ids", [])}
                verdict = verify(retrieval)
                row["conj" if flag else "base"] = {
                    "paths": len(paths),
                    "p0_gold_events": len(p0_events & set(gold)),
                    "p0_gold_outcome": bool(gold) and gold[-1] in p0_events,
                    "p0_gold_article": bool(p0_articles & gold_articles),
                    "p0_conjunction_support": p0.get("conjunction_support"),
                    **verdict,
                    "correct": verdict["committed"] and verdict["decision"] == q["expected_label"],
                }
            rows.append(row)
            if (index + 1) % 20 == 0:
                print(f"  {index + 1}/{len(questions)} ({time.time() - started:.0f}s)", flush=True)

    def summarize(key: str) -> dict:
        c = collections.Counter()
        for row in rows:
            item = row[key]
            c["n"] += 1
            c["p0_gold_outcome"] += item["p0_gold_outcome"]
            c["p0_gold_article"] += item["p0_gold_article"]
            c["p0_any_gold_event"] += item["p0_gold_events"] > 0
            c["committed"] += item["committed"]
            c["correct"] += item["correct"]
        return dict(c)

    print("\nconjunction_aware=False:", summarize("base"))
    print("conjunction_aware=True :", summarize("conj"))
    by_type = collections.defaultdict(lambda: collections.Counter())
    for row in rows:
        for key in ("base", "conj"):
            by_type[row["question_type"]][f"{key}_commit"] += row[key]["committed"]
            by_type[row["question_type"]][f"{key}_correct"] += row[key]["correct"]
            by_type[row["question_type"]][f"{key}_article"] += row[key]["p0_gold_article"]
        by_type[row["question_type"]]["n"] += 1
    print(f"\n{'loại':<20}{'n':>4} | {'bài đúng':>8}{'commit':>7}{'đúng':>5} | {'bài đúng':>8}{'commit':>7}{'đúng':>5}  (tắt | bật)")
    for name in sorted(by_type):
        c = by_type[name]
        print(f"{name:<20}{c['n']:>4} | {c['base_article']:>8}{c['base_commit']:>7}{c['base_correct']:>5} | "
              f"{c['conj_article']:>8}{c['conj_commit']:>7}{c['conj_correct']:>5}")
    gates = collections.Counter(row["conj"]["status"] for row in rows if not row["conj"]["committed"])
    print("\nLý do không commit (bật):", dict(gates.most_common()))
    print(f"Thời gian: {time.time() - started:.0f}s")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps({"note": "lexical hashing proxy, không phải BGE-M3",
                                                 "split": args.split, "step2": memory["report"], "rows": rows},
                                                ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
