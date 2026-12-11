#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 4 v4.2 - Selective query-aware LegalSCM verification.

Step 4 phân tích raw query trước khi xác minh path và chọn route bảo thủ:
1. Direct claim chỉ kiểm tra topology với endpoint grounding, không chạy SCM.
2. Standard causal claim chỉ chạy LegalSCM factual validation.
3. Explicit counterfactual/necessity claim mới chạy hard ``do()``.

Mặc định chỉ Step-3 path id 0 được chạy structural verification; các path phụ
chỉ được topology-validate. Node-deletion reachability vẫn có thể dùng dưới
mode ``path_ablation`` và được lưu như diagnostic khi intervention được bật.

Ngữ cảnh thực tế của LegalSCM (``factual_context_mode``):
- ``seed_only`` (mặc định, giữ nguyên hành vi v1): chỉ seed của path là TRUE.
- ``query_grounded`` (cho quy tắc nhiều điều kiện của bộ quy tắc v2): các dữ
  kiện được nêu trong phần tình huống của câu hỏi được ánh xạ vào sự kiện của
  LegalSCM. Path chỉ được xác nhận khi mọi mệnh đề dữ kiện đều ánh xạ được và
  outcome của path khớp với nhận định trong câu hỏi.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Optional

import networkx as nx
import numpy as np
import pandas as pd

from causal_core import (
    CounterfactualStatus,
    EventState,
    LegalSCM,
)


# ============================================================
# DEFAULT CONFIGURATION
# ============================================================

GRAPH_PATH = "data/legal_causal_knowledge_graph.graphml"
MEMORY_PATH = "data/causal_memory.csv"
RULES_PATH = "data/blhs_rules_final_all_normalized.json"
RETRIEVAL_RESULT_PATH = "data/retrieval_result.json"
OUTPUT_PATH = "data/counterfactual_verification_result.json"

STRUCTURAL_SCM_MODE = "structural_scm"
PATH_ABLATION_MODE = "path_ablation"
DEFAULT_COUNTERFACTUAL_MODE = STRUCTURAL_SCM_MODE

# Giữ `query-aware` để Step 5.5 và runner nhận diện compatibility.
# Giữ nguyên giá trị v1 để kết quả seed_only giống hệt các lần chạy đã lưu.
STEP4_VERSION = "4.3-selective-query-aware-legal-scm"

# Ngữ cảnh thực tế cho LegalSCM. seed_only là hành vi của v1.
FACTUAL_CONTEXT_SEED_ONLY = "seed_only"
FACTUAL_CONTEXT_QUERY_GROUNDED = "query_grounded"
FACTUAL_CONTEXT_MODES = (
    FACTUAL_CONTEXT_SEED_ONLY,
    FACTUAL_CONTEXT_QUERY_GROUNDED,
)
DEFAULT_FACTUAL_CONTEXT_MODE = FACTUAL_CONTEXT_SEED_ONLY
IMPLEMENTED_FACTUAL_CONTEXT_MODES = (FACTUAL_CONTEXT_SEED_ONLY, FACTUAL_CONTEXT_QUERY_GROUNDED)

# Chế độ query_grounded: nhận định được đánh giá trong các thế giới dựng từ dữ kiện của câu hỏi.
QUERY_GROUNDING_VERSION = "1.1-grounded-worlds-source-texts"
QUERY_GROUNDED_ROUTE = "legal_scm_query_grounded"
GROUNDED_DIRECT_RULE_ROUTE = "grounded_direct_rule"
# Số dữ kiện "chưa xác định" tối đa được duyệt mọi cách gán (2^n thế giới).
QUERY_GROUNDED_MAX_UNKNOWN = 4
QUERY_GROUNDED_DECISION_SCORE = 0.85
QUERY_GROUNDED_UNCERTAIN_SCORE = 0.75


def require_implemented_factual_context(mode: str) -> None:
    if mode not in FACTUAL_CONTEXT_MODES:
        raise ValueError(f"factual_context_mode không hợp lệ: {mode!r}")
    if mode not in IMPLEMENTED_FACTUAL_CONTEXT_MODES:
        raise NotImplementedError(
            f"factual_context_mode={mode} chưa hoàn thiện ở Bước 4; "
            "hiện chỉ dùng được seed_only."
        )

# Tỉ lệ tối thiểu số token của tên sự kiện xuất hiện trong mệnh đề.
GROUNDING_MIN_NAME_COVERAGE = 0.80
# Khi tìm sự kiện mà nhận định nói tới: các tên giải thích được số token của
# nhận định kém tên tốt nhất không quá ngưỡng này vẫn được xét (chỉnh trên dev).
CLAIM_REFERENT_CLAUSE_TOLERANCE = 0.25

# Cache model theo file + mtime để batch không parse 2.884 rules mỗi câu.
_LEGAL_SCM_CACHE: dict[tuple[str, int], LegalSCM] = {}

# Điểm thưởng cho evidence thuộc primary path.
PRIMARY_PATH_EVIDENCE_BONUS = 0.12

# Mục tiêu của benchmark hiện tại chủ yếu là chuỗi hai hop.
DEFAULT_TARGET_HOPS = 2

# Số hop tối đa khi tìm đường thay thế trong node-deletion diagnostic.
DEFAULT_MAX_CF_HOPS = 3

# Số đường thay thế tối đa được lưu cho mỗi intervention.
DEFAULT_MAX_CF_PATHS = 30

# Số evidence KEEP tối đa trả về.
DEFAULT_VERIFIED_TOP_K = 10

# Ngưỡng phân loại evidence.
DEFAULT_KEEP_THRESHOLD = 0.52
DEFAULT_REJECT_THRESHOLD = 0.34

# Ngưỡng dùng để kết luận mediator có cần thiết hay không.
#
# Nếu điểm đường thay thế >= ngưỡng này:
#   mediator không cần thiết hoàn toàn -> CONTRADICTED
#
# Nếu không tồn tại đường thay thế:
#   mediator cần thiết trong graph -> SUPPORTED
DEFAULT_ALTERNATIVE_PATH_THRESHOLD = 0.35

# Giới hạn số mediator được kiểm tra trên một path.
# Với graph hiện tại chủ yếu là path hai hop nên giá trị 5 là đủ.
DEFAULT_MAX_MEDIATORS_PER_PATH = 5

# Hệ số giảm điểm theo số hop.
HOP_DECAY = 0.84

# Trọng số đánh giá evidence.
PATH_SUPPORT_WEIGHT = 0.38
COUNTERFACTUAL_SUPPORT_WEIGHT = 0.32
SEMANTIC_EVIDENCE_WEIGHT = 0.16
GRAPH_EVIDENCE_WEIGHT = 0.14

# Điểm cơ sở cho các trường hợp intervention.
NECESSARY_MEDIATOR_SCORE = 0.85
PARTIALLY_NECESSARY_SCORE = 0.60
NON_NECESSARY_SCORE = 0.25
DIRECT_PATH_SUPPORT_SCORE = 0.70
UNRESOLVED_BASE_SCORE = 0.35


# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class AlternativeCausalPath:
    """
    Một causal path thay thế được tìm thấy sau khi loại mediator.

    Ví dụ original path:

        A -> B -> C

    Node-deletion ablation:

        delete(B) from the graph view

    Alternative path có thể là:

        A -> D -> C
    """

    start_event_node: str
    start_event_id: str
    start_event_name: str

    end_event_node: str
    end_event_id: str
    end_event_name: str

    event_nodes: list[str]
    event_ids: list[str]
    event_names: list[str]

    rule_ids: list[str]
    article_ids: list[str]

    hop_count: int
    path_score: float


@dataclass
class MediatorIntervention:
    """Auditable result for one mediator perturbation.

    ``verification_method`` distinguishes two non-equivalent operations:
    ``node_deletion_reachability`` removes a graph node for a bounded topology
    diagnostic, whereas ``legal_scm_do_intervention`` fixes the mediator state,
    disables its incoming rule mechanisms, and recomputes the structural world.

    ``intervention_status`` is NECESSARY, PARTIALLY_NECESSARY,
    NON_NECESSARY, or UNRESOLVED relative to the selected method.
    """

    mediator_index: int

    mediator_event_node: str
    mediator_event_id: str
    mediator_event_name: str

    removed_nodes: list[str]

    alternative_paths: list[dict[str, Any]]
    best_alternative_path_score: float

    intervention_status: str
    necessity_score: float
    explanation: str

    # Structural SCM metadata. Baseline records keep the defaults below.
    verification_method: str = "node_deletion_reachability"
    intervention_assignment: dict[str, str] = field(default_factory=dict)
    structural_status: str = ""
    factual_mediator_state: str = ""
    factual_outcome: str = ""
    counterfactual_outcome: str = ""
    outcome_changed: Optional[bool] = None
    disabled_rule_ids: list[str] = field(default_factory=list)
    newly_activated_rule_ids: list[str] = field(default_factory=list)
    alternative_outcome_rule_ids: list[str] = field(default_factory=list)
    recomputed_context_event_ids: list[str] = field(default_factory=list)


@dataclass
class PathVerification:
    """
    Kết quả xác minh một causal path từ Step 3.

    Giữ các trường cũ như:
        seed_event_id
        original_outcome_event_id
        status
        consistency_score

    để Step 5 và Step 5.5 tiếp tục sử dụng được.
    """

    original_path_id: int

    seed_event_id: str
    seed_event_name: str

    original_outcome_event_id: str
    original_outcome_event_name: str

    original_event_nodes: list[str]
    original_event_ids: list[str]
    original_event_names: list[str]

    original_rule_ids: list[str]
    original_article_ids: list[str]

    original_path_score: float
    original_hop_count: int

    intervention_type: str
    mediator_interventions: list[dict[str, Any]]

    status: str
    consistency_score: float
    explanation: str

    # Các trường tương thích với output cũ.
    # Bản mới không sinh counterfactual event phủ định.
    counterfactual_candidates: list[dict[str, Any]] = field(
        default_factory=list
    )
    counterfactual_to_same_outcome: list[dict[str, Any]] = field(
        default_factory=list
    )
    counterfactual_to_opposite_outcome: list[dict[str, Any]] = field(
        default_factory=list
    )
    opposite_outcome_candidates: list[dict[str, Any]] = field(
        default_factory=list
    )

    # Compact audit payload; downstream Step 5 ignores unknown additive fields.
    counterfactual_summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvidenceVerification:
    original_rank: int
    rule_id: str
    article_id: str

    original_final_score: float
    semantic_score: float
    graph_score: float

    path_support_score: float
    counterfactual_support_score: float

    verification_score: float
    decision: str

    verified_path_ids: list[int] = field(
        default_factory=list
    )
    rejected_path_ids: list[int] = field(
        default_factory=list
    )
    unresolved_path_ids: list[int] = field(
        default_factory=list
    )

    reasons: list[str] = field(
        default_factory=list
    )

    original_evidence: dict[str, Any] = field(
        default_factory=dict
    )


@dataclass
class VerificationResult:
    query: str

    configuration: dict[str, Any]
    statistics: dict[str, Any]

    path_verifications: list[dict[str, Any]]

    verified_evidence: list[dict[str, Any]]
    uncertain_evidence: list[dict[str, Any]]
    removed_evidence: list[dict[str, Any]]

    consistency_score: float
    confidence: float

    # Kết luận toàn cục ở cấp độ claim/câu hỏi.
    final_decision: str = "UNCERTAIN"
    decision_score: float = 0.0
    decision_explanation: str = ""

    # Path đại diện được Step 5 và Step 5.5 ưu tiên sử dụng.
    primary_path_ids: list[int] = field(default_factory=list)

    # Kết quả phân tích câu hỏi phản thực tế.
    query_analysis: dict[str, Any] = field(default_factory=dict)

    verification_method: str = (
        "query_aware_graph_intervention_v3"
    )


# ============================================================
# GENERAL HELPERS
# ============================================================

def safe_string(value: Any) -> str:
    """Chuyển giá trị sang chuỗi và xử lý NaN/None."""

    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return str(value).strip()


def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:
    """Chuyển giá trị sang float an toàn."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return default

    if not math.isfinite(number):
        return default

    return number


def safe_int(
    value: Any,
    default: int = 0,
) -> int:
    """Chuyển giá trị sang int an toàn."""

    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def split_csv_values(value: Any) -> list[str]:
    """
    Chuyển chuỗi phân cách bằng dấu phẩy thành list.

    Ví dụ:
        "R1,R2,R3" -> ["R1", "R2", "R3"]
    """

    text = safe_string(value)

    if not text:
        return []

    return [
        item.strip()
        for item in text.split(",")
        if item.strip()
    ]


def ensure_string_list(value: Any) -> list[str]:
    """
    Chuẩn hóa dữ liệu về list[str].

    Chấp nhận:
        - list
        - tuple
        - set
        - chuỗi CSV
        - chuỗi JSON list
        - None
    """

    if value is None:
        return []

    if isinstance(value, list):
        return unique_preserve_order(
            safe_string(item)
            for item in value
        )

    if isinstance(value, (tuple, set)):
        return unique_preserve_order(
            safe_string(item)
            for item in value
        )

    text = safe_string(value)

    if not text:
        return []

    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)

            if isinstance(parsed, list):
                return unique_preserve_order(
                    safe_string(item)
                    for item in parsed
                )
        except json.JSONDecodeError:
            pass

    return split_csv_values(text)


def unique_preserve_order(
    values: Iterable[Any],
) -> list[str]:
    """Loại trùng nhưng giữ nguyên thứ tự xuất hiện."""

    result: list[str] = []
    seen: set[str] = set()

    for value in values:
        text = safe_string(value)

        if text and text not in seen:
            seen.add(text)
            result.append(text)

    return result


def clamp(
    value: float,
    lower: float = 0.0,
    upper: float = 1.0,
) -> float:
    """Đưa giá trị vào đoạn [lower, upper]."""

    return max(
        lower,
        min(upper, value),
    )


def event_id_from_node(
    graph: nx.Graph,
    node_id: str,
) -> str:
    """Lấy event_id từ EVENT node."""

    if node_id not in graph:
        return safe_string(node_id).removeprefix(
            "EVENT::"
        )

    data = graph.nodes[node_id]

    return (
        safe_string(data.get("event_id"))
        or safe_string(node_id).removeprefix(
            "EVENT::"
        )
    )


def event_name_from_node(
    graph: nx.Graph,
    node_id: str,
) -> str:
    """Lấy event_name hiển thị của EVENT node."""

    if node_id not in graph:
        return event_id_from_node(
            graph,
            node_id,
        )

    data = graph.nodes[node_id]

    return (
        safe_string(data.get("event_name"))
        or safe_string(data.get("label"))
        or safe_string(data.get("name"))
        or event_id_from_node(
            graph,
            node_id,
        )
    )


def is_event_node(
    graph: nx.Graph,
    node_id: str,
) -> bool:
    """Kiểm tra node có phải EVENT hay không."""

    if node_id not in graph:
        return False

    node_type = safe_string(
        graph.nodes[node_id].get("node_type")
    ).upper()

    return (
        node_type == "EVENT"
        or safe_string(node_id).startswith("EVENT::")
    )


def json_serializable(data: Any) -> Any:
    """Chuyển numpy và các object lồng nhau sang JSON-compatible."""

    if isinstance(data, np.generic):
        return data.item()

    if isinstance(data, Path):
        return str(data)

    if isinstance(data, dict):
        return {
            str(key): json_serializable(value)
            for key, value in data.items()
        }

    if isinstance(data, (list, tuple, set)):
        return [
            json_serializable(value)
            for value in data
        ]

    return data


# ============================================================
# RESOURCE STORE
# ============================================================

class CounterfactualResourceStore:
    """
    Nạp dữ liệu cần thiết cho graph intervention.

    Bản v2 chỉ cần:
        - legal causal graph
        - causal memory
        - retrieval result của Step 3

    Không còn cần:
        - sentence-transformers
        - embeddings
        - counterfactual_event_map.json
        - semantic mapping
    """

    def __init__(
        self,
        *,
        graph_path: str,
        memory_path: str,
        retrieval_result_path: str,
        rules_path: Optional[str] = RULES_PATH,

        # Giữ lại các tham số dưới đây để tương thích với
        # 5_5_generate_pipeline_predictions.py và CLI cũ.
        embeddings_path: Optional[str] = None,
        counterfactual_map_path: Optional[str] = None,
        model_name: Optional[str] = None,
        enable_semantic_mapping: bool = False,
        **_: Any,
    ) -> None:
        self.graph_path = Path(graph_path)
        self.memory_path = Path(memory_path)
        self.retrieval_result_path = Path(
            retrieval_result_path
        )
        self.rules_path = Path(rules_path) if rules_path else None
        self.legal_scm: Optional[LegalSCM] = None
        self.scm_load_error = ""

        # Chỉ lưu để compatibility, không dùng trong thuật toán.
        self.embeddings_path = (
            Path(embeddings_path)
            if embeddings_path
            else None
        )
        self.counterfactual_map_path = (
            Path(counterfactual_map_path)
            if counterfactual_map_path
            else None
        )
        self.model_name = safe_string(model_name)
        self.enable_semantic_mapping = False

        self.graph = self._load_graph()
        self.memory_df = self._load_memory()
        self.retrieval_result = (
            self._load_retrieval_result()
        )
        self.legal_scm = self._load_legal_scm()

        self._validate_resources()
        self._build_lookup_tables()

        self.causal_event_graph = (
            self._build_causal_event_graph()
        )

        self._validate_retrieval_result()

    # --------------------------------------------------------
    # LOADERS
    # --------------------------------------------------------

    def _load_legal_scm(self) -> Optional[LegalSCM]:
        if self.rules_path is None:
            self.scm_load_error = "Không cấu hình rules_path."
            return None
        if not self.rules_path.exists():
            self.scm_load_error = (
                f"Không tìm thấy normalized rules: {self.rules_path}"
            )
            print("Warning:", self.scm_load_error)
            return None

        resolved = self.rules_path.resolve()
        cache_key = (str(resolved), resolved.stat().st_mtime_ns)
        cached = _LEGAL_SCM_CACHE.get(cache_key)
        if cached is not None:
            print(f"Using cached LegalSCM: {resolved}")
            return cached

        print(f"Loading LegalSCM rules: {resolved}")
        try:
            with resolved.open("r", encoding="utf-8") as file:
                records = json.load(file)
            if not isinstance(records, list):
                raise ValueError("Normalized rules phải là JSON array.")
            valid_records = [
                item for item in records if isinstance(item, dict)
            ]
            if len(valid_records) != len(records):
                raise ValueError(
                    "Normalized rules chứa record không phải JSON object."
                )
            model = LegalSCM.from_records(valid_records)
        except Exception as error:
            self.scm_load_error = f"{type(error).__name__}: {error}"
            print("Warning: không thể load LegalSCM:", self.scm_load_error)
            return None

        # Xóa cache cũ của cùng file sau khi nội dung thay đổi.
        for old_key in list(_LEGAL_SCM_CACHE):
            if old_key[0] == str(resolved) and old_key != cache_key:
                _LEGAL_SCM_CACHE.pop(old_key, None)
        _LEGAL_SCM_CACHE[cache_key] = model
        print(
            "LegalSCM loaded:",
            len(model.rules),
            "rules,",
            len(model.event_ids),
            "events",
        )
        return model

    def _load_graph(
        self,
    ) -> nx.MultiDiGraph | nx.DiGraph:
        if not self.graph_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy graph: "
                f"{self.graph_path}"
            )

        print(
            f"Loading graph: {self.graph_path}"
        )

        graph = nx.read_graphml(
            self.graph_path
        )

        if not graph.is_directed():
            raise ValueError(
                "Legal causal graph phải là đồ thị "
                "có hướng."
            )

        return graph

    def _load_memory(
        self,
    ) -> pd.DataFrame:
        if not self.memory_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy memory: "
                f"{self.memory_path}"
            )

        print(
            f"Loading memory: {self.memory_path}"
        )

        memory_df = pd.read_csv(
            self.memory_path,
            dtype=str,
            keep_default_na=False,
        )

        required_columns = {
            "memory_id",
            "memory_type",
            "graph_node_id",
        }

        missing_columns = (
            required_columns
            - set(memory_df.columns)
        )

        if missing_columns:
            raise ValueError(
                "Causal memory thiếu cột: "
                f"{sorted(missing_columns)}"
            )

        memory_df["memory_id"] = pd.to_numeric(
            memory_df["memory_id"],
            errors="raise",
        ).astype(np.int64)

        memory_df["memory_type"] = (
            memory_df["memory_type"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        memory_df["graph_node_id"] = (
            memory_df["graph_node_id"]
            .astype(str)
            .str.strip()
        )

        return memory_df

    def _load_retrieval_result(
        self,
    ) -> dict[str, Any]:
        if not self.retrieval_result_path.exists():
            raise FileNotFoundError(
                "Không tìm thấy retrieval result: "
                f"{self.retrieval_result_path}"
            )

        print(
            "Loading retrieval result: "
            f"{self.retrieval_result_path}"
        )

        with self.retrieval_result_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            result = json.load(file)

        if not isinstance(result, dict):
            raise ValueError(
                "Retrieval result phải là một JSON object."
            )

        required_keys = {
            "query",
            "causal_paths",
            "evidence",
        }

        missing_keys = (
            required_keys
            - set(result.keys())
        )

        if missing_keys:
            raise ValueError(
                "Retrieval result thiếu trường: "
                f"{sorted(missing_keys)}"
            )

        if not isinstance(
            result.get("causal_paths"),
            list,
        ):
            raise ValueError(
                "`causal_paths` phải là list."
            )

        if not isinstance(
            result.get("evidence"),
            list,
        ):
            raise ValueError(
                "`evidence` phải là list."
            )

        return result

    # --------------------------------------------------------
    # RESOURCE VALIDATION
    # --------------------------------------------------------

    def _validate_resources(
        self,
    ) -> None:
        graph_nodes = set(
            self.graph.nodes
        )

        memory_nodes = {
            node_id
            for node_id in self.memory_df[
                "graph_node_id"
            ].tolist()
            if node_id
        }

        missing_nodes = (
            memory_nodes - graph_nodes
        )

        if missing_nodes:
            examples = sorted(
                missing_nodes
            )[:10]

            raise ValueError(
                "Memory chứa graph_node_id không tồn tại "
                "trong graph. Ví dụ: "
                f"{examples}"
            )

        memory_types = set(
            self.memory_df[
                "memory_type"
            ].tolist()
        )

        if "EVENT" not in memory_types:
            raise ValueError(
                "Causal memory không có EVENT record."
            )

        if "RULE" not in memory_types:
            raise ValueError(
                "Causal memory không có RULE record."
            )

        event_nodes = [
            node_id
            for node_id in self.graph.nodes
            if is_event_node(
                self.graph,
                node_id,
            )
        ]

        if not event_nodes:
            raise ValueError(
                "Graph không chứa EVENT node."
            )

        print("Resource validation: OK")

    def _validate_retrieval_result(
        self,
    ) -> None:
        """
        Kiểm tra nhẹ retrieval result.

        Không dừng toàn bộ pipeline nếu có một số path lỗi;
        PathVerifier sẽ đánh dấu các path đó là UNRESOLVED.
        """

        causal_paths = (
            self.retrieval_result.get(
                "causal_paths",
                [],
            )
        )

        invalid_count = 0

        for path in causal_paths:
            if not isinstance(path, dict):
                invalid_count += 1
                continue

            event_nodes = self.get_path_event_nodes(
                path
            )

            if len(event_nodes) < 2:
                invalid_count += 1

        if invalid_count:
            print(
                "Warning:",
                invalid_count,
                "causal path không có đủ hai EVENT node."
            )

    # --------------------------------------------------------
    # LOOKUP TABLES
    # --------------------------------------------------------

    def _build_lookup_tables(
        self,
    ) -> None:
        self.memory_by_id = (
            self.memory_df.set_index(
                "memory_id",
                drop=False,
            )
        )

        self.event_df = self.memory_df[
            self.memory_df["memory_type"]
            == "EVENT"
        ].copy()

        self.rule_df = self.memory_df[
            self.memory_df["memory_type"]
            == "RULE"
        ].copy()

        self.event_by_node: dict[
            str,
            pd.Series,
        ] = {}

        self.event_node_by_id: dict[
            str,
            str,
        ] = {}

        self.rule_by_id: dict[
            str,
            pd.Series,
        ] = {}

        for _, row in self.event_df.iterrows():
            node_id = safe_string(
                row.get("graph_node_id")
            )

            if not node_id:
                continue

            event_id = (
                safe_string(
                    row.get("event_id")
                )
                or event_id_from_node(
                    self.graph,
                    node_id,
                )
            )

            self.event_by_node[node_id] = row

            if event_id:
                self.event_node_by_id[
                    event_id
                ] = node_id

        for _, row in self.rule_df.iterrows():
            rule_id = safe_string(
                row.get("rule_id")
            )

            if rule_id:
                self.rule_by_id[
                    rule_id
                ] = row

    # --------------------------------------------------------
    # EVENT GRAPH
    # --------------------------------------------------------

    def _build_causal_event_graph(
        self,
    ) -> nx.DiGraph:
        """
        Tạo graph chỉ gồm EVENT node và CAUSES edge.

        Multi-edge giữa cùng hai event được gộp thành một edge,
        đồng thời hợp nhất:
            - rule_ids
            - article_ids
            - support_count
        """

        causal_graph = nx.DiGraph()

        for node_id, data in self.graph.nodes(
            data=True
        ):
            if is_event_node(
                self.graph,
                node_id,
            ):
                causal_graph.add_node(
                    node_id,
                    **dict(data),
                )

        if self.graph.is_multigraph():
            edge_iterator = self.graph.edges(
                keys=True,
                data=True,
            )

            for (
                source,
                target,
                _,
                edge_data,
            ) in edge_iterator:
                self._merge_causal_edge(
                    graph=causal_graph,
                    source=source,
                    target=target,
                    data=edge_data,
                )
        else:
            for (
                source,
                target,
                edge_data,
            ) in self.graph.edges(
                data=True
            ):
                self._merge_causal_edge(
                    graph=causal_graph,
                    source=source,
                    target=target,
                    data=edge_data,
                )

        print(
            "Causal event graph:",
            causal_graph.number_of_nodes(),
            "events,",
            causal_graph.number_of_edges(),
            "causal edges",
        )

        return causal_graph

    @staticmethod
    def _merge_causal_edge(
        *,
        graph: nx.DiGraph,
        source: str,
        target: str,
        data: dict[str, Any],
    ) -> None:
        relation = safe_string(
            data.get("relation")
        ).upper()

        if relation != "CAUSES":
            return

        if (
            source not in graph
            or target not in graph
        ):
            return

        rule_ids = ensure_string_list(
            data.get("rule_ids")
        )

        if not rule_ids:
            rule_id = safe_string(
                data.get("rule_id")
            )

            if rule_id:
                rule_ids = [rule_id]

        article_ids = ensure_string_list(
            data.get("article_ids")
        )

        if not article_ids:
            article_id = safe_string(
                data.get("article_id")
            )

            if article_id:
                article_ids = [article_id]

        support_count = max(
            1,
            safe_int(
                data.get("support_count"),
                default=1,
            ),
        )

        if graph.has_edge(
            source,
            target,
        ):
            existing = graph[
                source
            ][target]

            existing["rule_ids"] = (
                unique_preserve_order(
                    list(
                        existing.get(
                            "rule_ids",
                            [],
                        )
                    )
                    + rule_ids
                )
            )

            existing["article_ids"] = (
                unique_preserve_order(
                    list(
                        existing.get(
                            "article_ids",
                            [],
                        )
                    )
                    + article_ids
                )
            )

            existing["support_count"] = (
                safe_int(
                    existing.get(
                        "support_count"
                    ),
                    default=0,
                )
                + support_count
            )
        else:
            graph.add_edge(
                source,
                target,
                relation="CAUSES",
                rule_ids=rule_ids,
                article_ids=article_ids,
                support_count=support_count,
            )

    # --------------------------------------------------------
    # PATH NORMALIZATION
    # --------------------------------------------------------

    def get_path_event_nodes(
        self,
        path: dict[str, Any],
    ) -> list[str]:
        """
        Chuẩn hóa EVENT node từ causal path của Step 3.

        Ưu tiên:
            1. path["event_nodes"]
            2. path["event_ids"]
            3. path["events"]

        Chỉ giữ node thực sự tồn tại trong causal_event_graph.
        """

        raw_event_nodes = ensure_string_list(
            path.get("event_nodes")
        )

        valid_event_nodes = [
            node_id
            for node_id in raw_event_nodes
            if node_id in self.causal_event_graph
        ]

        if len(valid_event_nodes) >= 2:
            return self._orient_path_event_nodes(
                path,
                valid_event_nodes,
            )

        raw_event_ids = ensure_string_list(
            path.get("event_ids")
        )

        mapped_nodes = [
            self.event_node_by_id[event_id]
            for event_id in raw_event_ids
            if event_id in self.event_node_by_id
        ]

        mapped_nodes = [
            node_id
            for node_id in mapped_nodes
            if node_id in self.causal_event_graph
        ]

        if len(mapped_nodes) >= 2:
            return self._orient_path_event_nodes(
                path,
                mapped_nodes,
            )

        raw_events = path.get("events")

        if isinstance(raw_events, list):
            fallback_nodes: list[str] = []

            for event in raw_events:
                if not isinstance(event, dict):
                    continue

                node_id = safe_string(
                    event.get("event_node")
                    or event.get("node_id")
                    or event.get("graph_node_id")
                )

                if (
                    node_id
                    and node_id
                    in self.causal_event_graph
                ):
                    fallback_nodes.append(
                        node_id
                    )
                    continue

                event_id = safe_string(
                    event.get("event_id")
                )

                mapped_node = (
                    self.event_node_by_id.get(
                        event_id
                    )
                )

                if (
                    mapped_node
                    and mapped_node
                    in self.causal_event_graph
                ):
                    fallback_nodes.append(
                        mapped_node
                    )

            return self._orient_path_event_nodes(
                path,
                unique_preserve_order(
                    fallback_nodes
                ),
            )

        return self._orient_path_event_nodes(
            path,
            valid_event_nodes,
        )

    def _orient_path_event_nodes(
        self,
        path: dict[str, Any],
        event_nodes: list[str],
    ) -> list[str]:
        """Đưa path về đúng chiều nhân quả: cause -> ... -> effect.

        Step 3 lưu path backward theo thứ tự seed -> predecessor. Vì vậy
        ``event_nodes`` của path backward cần được đảo trước khi Step 4 dùng
        node đầu làm seed/cause và node cuối làm outcome/effect.

        Hàm cũng tự kiểm tra hai chiều để tương thích với retrieval result cũ
        hoặc dữ liệu được tạo từ phiên bản khác của Step 3.
        """

        nodes = unique_preserve_order(event_nodes)

        if len(nodes) < 2:
            return nodes

        direction = safe_string(
            path.get("direction")
        ).lower()

        preferred = (
            list(reversed(nodes))
            if direction == "backward"
            else list(nodes)
        )

        def is_valid_chain(candidate: list[str]) -> bool:
            return all(
                self.causal_event_graph.has_edge(source, target)
                for source, target in zip(
                    candidate[:-1],
                    candidate[1:],
                )
            )

        if is_valid_chain(preferred):
            return preferred

        reversed_preferred = list(reversed(preferred))

        if is_valid_chain(reversed_preferred):
            return reversed_preferred

        # Giữ thứ tự ưu tiên để verifier có thể đánh dấu path sai cấu trúc.
        return preferred

    def get_path_rule_ids(
        self,
        path: dict[str, Any],
        event_nodes: Optional[list[str]] = None,
    ) -> list[str]:
        """
        Lấy rule_ids từ path.

        Nếu Step 3 không cung cấp rule_ids, suy ra từ các CAUSES edge.
        """

        rule_ids = ensure_string_list(
            path.get("rule_ids")
        )

        if rule_ids:
            return rule_ids

        nodes = (
            event_nodes
            if event_nodes is not None
            else self.get_path_event_nodes(path)
        )

        inferred_rule_ids: list[str] = []

        for source, target in zip(
            nodes[:-1],
            nodes[1:],
        ):
            if self.causal_event_graph.has_edge(
                source,
                target,
            ):
                edge_data = (
                    self.causal_event_graph[
                        source
                    ][target]
                )

                inferred_rule_ids.extend(
                    ensure_string_list(
                        edge_data.get(
                            "rule_ids"
                        )
                    )
                )

        return unique_preserve_order(
            inferred_rule_ids
        )

    def get_path_article_ids(
        self,
        path: dict[str, Any],
        event_nodes: Optional[list[str]] = None,
    ) -> list[str]:
        """
        Lấy article_ids từ path.

        Nếu Step 3 không cung cấp, suy ra từ các CAUSES edge.
        """

        article_ids = ensure_string_list(
            path.get("article_ids")
        )

        if article_ids:
            return article_ids

        nodes = (
            event_nodes
            if event_nodes is not None
            else self.get_path_event_nodes(path)
        )

        inferred_article_ids: list[str] = []

        for source, target in zip(
            nodes[:-1],
            nodes[1:],
        ):
            if self.causal_event_graph.has_edge(
                source,
                target,
            ):
                edge_data = (
                    self.causal_event_graph[
                        source
                    ][target]
                )

                inferred_article_ids.extend(
                    ensure_string_list(
                        edge_data.get(
                            "article_ids"
                        )
                    )
                )

        return unique_preserve_order(
            inferred_article_ids
        )

    def calculate_path_score(
        self,
        event_nodes: list[str],
    ) -> float:
        """
        Tính điểm structural support của path.

        Điểm dựa trên:
            - support_count của từng CAUSES edge
            - độ dài path
        """

        if len(event_nodes) < 2:
            return 0.0

        edge_support_scores: list[float] = []

        for source, target in zip(
            event_nodes[:-1],
            event_nodes[1:],
        ):
            if not self.causal_event_graph.has_edge(
                source,
                target,
            ):
                return 0.0

            edge_data = (
                self.causal_event_graph[
                    source
                ][target]
            )

            support_count = max(
                1,
                safe_int(
                    edge_data.get(
                        "support_count"
                    ),
                    default=1,
                ),
            )

            normalized_support = min(
                1.0,
                math.log1p(
                    support_count
                )
                / math.log(4.0),
            )

            edge_support_scores.append(
                normalized_support
            )

        average_support = (
            sum(edge_support_scores)
            / len(edge_support_scores)
        )

        hop_count = len(event_nodes) - 1

        return clamp(
            average_support
            * (
                HOP_DECAY
                ** max(
                    0,
                    hop_count - 1,
                )
            )
        )   

# ============================================================
# NODE-DELETION REACHABILITY DIAGNOSTIC
# ============================================================

class NodeDeletionPathSearcher:
    """Find bounded alternative paths in the induced graph ``G[V - {M}]``.

    This is a topological ablation diagnostic.  It removes a node and its
    incident edges from a NetworkX view; it does not fix an SCM variable or
    replace a structural equation and must never be interpreted as ``do()``.
    """

    def __init__(self, store: CounterfactualResourceStore) -> None:
        self.store = store

    def find_alternative_paths(
        self,
        *,
        start_node: str,
        end_node: str,
        removed_nodes: Iterable[str],
        max_hops: int,
        max_paths: int,
    ) -> list[AlternativeCausalPath]:
        graph = self.store.causal_event_graph
        removed = {safe_string(node) for node in removed_nodes if safe_string(node)}

        if start_node not in graph or end_node not in graph:
            return []
        if start_node in removed or end_node in removed:
            return []

        view = nx.subgraph_view(
            graph,
            filter_node=lambda node: node not in removed,
        )

        results: list[AlternativeCausalPath] = []
        try:
            paths = nx.all_simple_paths(
                view,
                source=start_node,
                target=end_node,
                cutoff=max_hops,
            )
            for event_nodes in paths:
                results.append(self._build_path(list(event_nodes)))
                if len(results) >= max_paths:
                    break
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

        results.sort(key=lambda item: item.path_score, reverse=True)
        return results[:max_paths]

    def _build_path(self, event_nodes: list[str]) -> AlternativeCausalPath:
        graph = self.store.causal_event_graph
        rule_ids: list[str] = []
        article_ids: list[str] = []

        for source, target in zip(event_nodes[:-1], event_nodes[1:]):
            edge = graph[source][target]
            rule_ids.extend(ensure_string_list(edge.get("rule_ids")))
            article_ids.extend(ensure_string_list(edge.get("article_ids")))

        return AlternativeCausalPath(
            start_event_node=event_nodes[0],
            start_event_id=event_id_from_node(graph, event_nodes[0]),
            start_event_name=event_name_from_node(graph, event_nodes[0]),
            end_event_node=event_nodes[-1],
            end_event_id=event_id_from_node(graph, event_nodes[-1]),
            end_event_name=event_name_from_node(graph, event_nodes[-1]),
            event_nodes=event_nodes,
            event_ids=[event_id_from_node(graph, node) for node in event_nodes],
            event_names=[event_name_from_node(graph, node) for node in event_nodes],
            rule_ids=unique_preserve_order(rule_ids),
            article_ids=unique_preserve_order(article_ids),
            hop_count=len(event_nodes) - 1,
            path_score=self.store.calculate_path_score(event_nodes),
        )


# Backward-compatible public alias for callers that imported the old,
# semantically ambiguous name. New code should use NodeDeletionPathSearcher.
CounterfactualGraphSearcher = NodeDeletionPathSearcher


# ============================================================
# PATH VERIFICATION
# ============================================================

class CounterfactualPathVerifier:
    """Validate path topology and optionally run node-deletion ablation.

    This compatibility class is the non-SCM baseline.  A one-hop path is valid
    without a mediator; multi-hop ablation only asks whether bounded graph
    reachability remains after deleting a mediator node.
    """

    def __init__(
        self,
        *,
        store: CounterfactualResourceStore,
        searcher: Optional[NodeDeletionPathSearcher] = None,
        **_: Any,
    ) -> None:
        self.store = store
        self.searcher = searcher or NodeDeletionPathSearcher(store)

    def verify_path(
        self,
        *,
        path_id: int,
        original_path: dict[str, Any],
        max_hops: int = DEFAULT_MAX_CF_HOPS,
        max_paths: int = DEFAULT_MAX_CF_PATHS,
        max_mediators: int = DEFAULT_MAX_MEDIATORS_PER_PATH,
        alternative_path_threshold: float = DEFAULT_ALTERNATIVE_PATH_THRESHOLD,
        run_interventions: bool = True,
        **_: Any,
    ) -> PathVerification:
        event_nodes = self.store.get_path_event_nodes(original_path)
        rule_ids = self.store.get_path_rule_ids(original_path, event_nodes)
        article_ids = self.store.get_path_article_ids(original_path, event_nodes)

        if len(event_nodes) < 2:
            return self._unresolved(
                path_id=path_id,
                explanation=(
                    "Không chuẩn hóa được ít nhất hai EVENT node từ path. "
                    "Hãy kiểm tra event_nodes/event_ids/events trong retrieval_result.json."
                ),
            )

        seed_node = event_nodes[0]
        outcome_node = event_nodes[-1]
        path_score = safe_float(
            original_path.get(
                "graph_score",
                original_path.get(
                    "path_score",
                    original_path.get("score"),
                ),
            ),
            default=self.store.calculate_path_score(event_nodes),
        )
        structural_path_score = self.store.calculate_path_score(
            event_nodes
        )

        if structural_path_score <= 0.0:
            return PathVerification(
                original_path_id=path_id,
                seed_event_id=event_id_from_node(
                    self.store.graph,
                    event_nodes[0],
                ),
                seed_event_name=event_name_from_node(
                    self.store.graph,
                    event_nodes[0],
                ),
                original_outcome_event_id=event_id_from_node(
                    self.store.graph,
                    event_nodes[-1],
                ),
                original_outcome_event_name=event_name_from_node(
                    self.store.graph,
                    event_nodes[-1],
                ),
                original_event_nodes=event_nodes,
                original_event_ids=[
                    event_id_from_node(self.store.graph, node)
                    for node in event_nodes
                ],
                original_event_names=[
                    event_name_from_node(self.store.graph, node)
                    for node in event_nodes
                ],
                original_rule_ids=rule_ids,
                original_article_ids=article_ids,
                original_path_score=0.0,
                original_hop_count=len(event_nodes) - 1,
                intervention_type="TOPOLOGY_PATH_VALIDATION_FAILED",
                mediator_interventions=[],
                status="CONTRADICTED",
                consistency_score=0.10,
                explanation=(
                    "Chuỗi EVENT không tạo thành các CAUSES edge liên tiếp "
                    "trong causal event graph, kể cả sau khi chuẩn hóa hướng."
                ),
            )

        if path_score <= 0.0:
            path_score = structural_path_score
        else:
            # graph_score của Step 3 có chứa semantic seed score. Giữ lại tín
            # hiệu đó nhưng không cho phép nó vượt qua kiểm tra cấu trúc.
            path_score = clamp(
                0.55 * path_score
                + 0.45 * structural_path_score
            )

        base_kwargs = dict(
            original_path_id=path_id,
            seed_event_id=event_id_from_node(self.store.graph, seed_node),
            seed_event_name=event_name_from_node(self.store.graph, seed_node),
            original_outcome_event_id=event_id_from_node(self.store.graph, outcome_node),
            original_outcome_event_name=event_name_from_node(self.store.graph, outcome_node),
            original_event_nodes=event_nodes,
            original_event_ids=[event_id_from_node(self.store.graph, n) for n in event_nodes],
            original_event_names=[event_name_from_node(self.store.graph, n) for n in event_nodes],
            original_rule_ids=rule_ids,
            original_article_ids=article_ids,
            original_path_score=path_score,
            original_hop_count=len(event_nodes) - 1,
        )

        # Một hop không có mediator để loại, nhưng đây vẫn là causal edge hợp lệ.
        if len(event_nodes) == 2:
            edge_exists = self.store.causal_event_graph.has_edge(seed_node, outcome_node)
            score = clamp(max(DIRECT_PATH_SUPPORT_SCORE, path_score)) if edge_exists else 0.10
            return PathVerification(
                **base_kwargs,
                intervention_type="DIRECT_EDGE_VALIDATION",
                mediator_interventions=[],
                status="SUPPORTED" if edge_exists else "CONTRADICTED",
                consistency_score=score,
                explanation=(
                    "Path trực tiếp một hop; không có mediator để can thiệp. "
                    "CAUSES edge tồn tại trong causal event graph."
                    if edge_exists else
                    "Path có hai EVENT node nhưng không tồn tại CAUSES edge tương ứng."
                ),
            )

        # Khi route không cần intervention, chỉ xác nhận topology của toàn
        # chuỗi. Không chạy node-deletion/alternative-path search.
        if not run_interventions:
            return PathVerification(
                **base_kwargs,
                intervention_type="TOPOLOGY_PATH_VALIDATION",
                mediator_interventions=[],
                status="SUPPORTED",
                consistency_score=clamp(max(0.52, path_score)),
                explanation=(
                    "Các EVENT node tạo thành chuỗi CAUSES liên tiếp; "
                    "route hiện tại không yêu cầu mediator intervention."
                ),
            )

        mediator_nodes = event_nodes[1:-1][:max_mediators]
        interventions: list[MediatorIntervention] = []

        for mediator_index, mediator_node in enumerate(mediator_nodes, start=1):
            alternatives = self.searcher.find_alternative_paths(
                start_node=seed_node,
                end_node=outcome_node,
                removed_nodes=[mediator_node],
                max_hops=max_hops,
                max_paths=max_paths,
            )
            best_score = alternatives[0].path_score if alternatives else 0.0

            if not alternatives:
                status = "NECESSARY"
                necessity_score = NECESSARY_MEDIATOR_SCORE
                explanation = "Loại mediator làm outcome không còn reachable trong giới hạn tìm kiếm."
            elif best_score >= alternative_path_threshold:
                status = "NON_NECESSARY"
                necessity_score = NON_NECESSARY_SCORE
                explanation = "Tồn tại đường thay thế đủ mạnh sau khi loại mediator."
            else:
                status = "PARTIALLY_NECESSARY"
                necessity_score = PARTIALLY_NECESSARY_SCORE
                explanation = "Có đường thay thế nhưng structural support thấp hơn ngưỡng."

            interventions.append(MediatorIntervention(
                mediator_index=mediator_index,
                mediator_event_node=mediator_node,
                mediator_event_id=event_id_from_node(self.store.graph, mediator_node),
                mediator_event_name=event_name_from_node(self.store.graph, mediator_node),
                removed_nodes=[mediator_node],
                alternative_paths=[asdict(path) for path in alternatives],
                best_alternative_path_score=best_score,
                intervention_status=status,
                necessity_score=necessity_score,
                explanation=explanation,
            ))

        if not interventions:
            return PathVerification(
                **base_kwargs,
                intervention_type="NODE_DELETION_ABLATION",
                mediator_interventions=[],
                status="UNRESOLVED",
                consistency_score=UNRESOLVED_BASE_SCORE,
                explanation="Không tìm được mediator hợp lệ để chạy node-deletion ablation.",
            )

        non_necessary = sum(item.intervention_status == "NON_NECESSARY" for item in interventions)
        partially = sum(item.intervention_status == "PARTIALLY_NECESSARY" for item in interventions)
        necessary = sum(item.intervention_status == "NECESSARY" for item in interventions)
        average_necessity = sum(item.necessity_score for item in interventions) / len(interventions)
        consistency = clamp(0.55 * average_necessity + 0.45 * path_score)

        # Một đường thay thế không phủ định sự tồn tại của path gốc.
        # Vì vậy path có các CAUSES edge hợp lệ luôn được xem là SUPPORTED.
        # Trạng thái NECESSARY/NON_NECESSARY chỉ được dùng ở tầng claim-aware
        # để đánh giá phát biểu như “mediator là bắt buộc” hoặc
        # “bỏ mediator nhưng outcome vẫn xảy ra”.
        status = "SUPPORTED"

        if non_necessary > 0:
            explanation = (
                f"Path gốc hợp lệ; {non_necessary}/{len(interventions)} mediator "
                "không phải mắt xích duy nhất vì tồn tại đường thay thế."
            )
        elif necessary > 0 or partially > 0:
            explanation = (
                f"Path gốc hợp lệ; node-deletion diagnostic cho thấy {necessary} mediator "
                f"cần thiết và {partially} mediator cần thiết một phần."
            )
        else:
            explanation = (
                "Path gốc hợp lệ nhưng tín hiệu về tính cần thiết của mediator "
                "không đủ mạnh."
            )

        # Không để đường thay thế kéo consistency của một path hợp lệ xuống quá thấp.
        consistency = clamp(max(0.52, consistency))

        return PathVerification(
            **base_kwargs,
            intervention_type="NODE_DELETION_ABLATION",
            mediator_interventions=[asdict(item) for item in interventions],
            status=status,
            consistency_score=consistency,
            explanation=explanation,
        )

    @staticmethod
    def _unresolved(*, path_id: int, explanation: str) -> PathVerification:
        return PathVerification(
            original_path_id=path_id,
            seed_event_id="",
            seed_event_name="",
            original_outcome_event_id="",
            original_outcome_event_name="",
            original_event_nodes=[],
            original_event_ids=[],
            original_event_names=[],
            original_rule_ids=[],
            original_article_ids=[],
            original_path_score=0.0,
            original_hop_count=0,
            intervention_type="NODE_DELETION_ABLATION",
            mediator_interventions=[],
            status="UNRESOLVED",
            consistency_score=UNRESOLVED_BASE_SCORE,
            explanation=explanation,
        )


# ============================================================
# QUERY FACT GROUNDING (quy tắc nhiều điều kiện của v2)
# ============================================================

# Từ chức năng bị bỏ khi so khớp. Không bỏ "không"/"chưa" vì chúng đổi nghĩa.
GROUNDING_STOPWORDS = frozenset({
    "của", "và", "là", "được", "cho", "trong", "khi", "nếu", "thì", "một",
    "các", "có", "với", "theo", "này", "đó", "những", "về", "để", "mà",
    "hoặc", "hay", "đã", "việc", "vẫn",
})
# Từ đổi nghĩa của mệnh đề: tên sự kiện và mệnh đề phải cùng có hoặc cùng
# không có (ví dụ "nhằm thực hiện tội X" khác "thực hiện hành vi của tội X").
GROUNDING_NEGATIONS = frozenset({"không", "chưa", "nhằm"})
# Số hiệu điểm/khoản/điều chỉ dùng để phân biệt các sự kiện giống nhau về chữ.
_GROUNDING_REF_TOKEN = re.compile(
    r"\b(điều|khoản|điểm)\s+(\d+[a-zđ]?|[a-zđ]|này)(?!\w)",
    re.IGNORECASE,
)
_GROUNDING_FOOTNOTE = re.compile(r"\[\d+\]")
# Số hiệu điều/khoản/điểm là con trỏ tham chiếu, không phải nội dung sự kiện.
_GROUNDING_REFERENCE = re.compile(
    r"\b(?:điều|khoản|điểm)\s+(?:\d+[a-zđ]?|[a-zđ])\b",
    re.IGNORECASE,
)
_GROUNDING_MODAL = re.compile(r"\bcó\s+thể\b")
# "Mục đích (là)" và "nhằm" cùng chỉ mục đích; chuẩn hóa về "nhằm" ở cả hai phía.
_GROUNDING_PURPOSE = re.compile(r"\bmục\s+đích\s+(?:là\s+)?")
# "tội phạm quy định tại Điều N" được thay bằng tên tội của Điều N.
_GROUNDING_CRIME_REFERENCE = re.compile(
    r"tội\s+phạm\s+quy\s+định\s+tại\s+điều\s+(\d+)\b(?!\s*(?:,|và|đến|của\s+bộ))",
    re.IGNORECASE,
)
# Chỉ các sự kiện mà toàn bộ tên là một nhóm tuổi của người thực hiện hành vi.
_GROUNDING_ACTOR_AGE = re.compile(
    r"^người\s+(?:từ\s+đủ\s+\d+\s+tuổi(?:\s+đến\s+dưới\s+\d+\s+tuổi)?"
    r"|chưa\s+đủ\s+\d+\s+tuổi|dưới\s+\d+\s+tuổi)"
    r"(?:\s+(?:phạm\s+tội|thực\s+hiện\s+tội\s+phạm))?$"
)
# Tuổi được nêu trực tiếp ("mới 15 tuổi"), không phải mốc tuổi ("đủ 16 tuổi").
_GROUNDING_STATED_AGE = re.compile(r"(?:^|\s)(\S+)\s+(\d{1,3})\s+tuổi\b")
_GROUNDING_AGE_BOUND_WORDS = frozenset({"đủ", "dưới", "đến", "trên", "từ", "quá"})
_GROUNDING_UNKNOWN_PREFIX = re.compile(
    r"^(?:chưa|không)\s+(?:xác\s+định\s+được|xác\s+định|rõ)\s+(?:là\s+)?"
)
_GROUNDING_UNKNOWN_SUFFIX = re.compile(
    r"\s*(?:có\s+xảy\s+ra\s+)?hay\s+(?:chưa|không)\s*$"
)
_GROUNDING_AGE_BANDS = (
    (re.compile(r"từ\s+đủ\s+(\d+)\s+tuổi\s+đến\s+dưới\s+(\d+)\s+tuổi"), "range"),
    (re.compile(r"chưa\s+đủ\s+(\d+)\s+tuổi"), "below"),
    (re.compile(r"dưới\s+(\d+)\s+tuổi"), "below"),
    (re.compile(r"từ\s+đủ\s+(\d+)\s+tuổi"), "from"),
)
# Mục đích chung ở cuối tên sự kiện ("... để thực hiện tội phạm", Điều 14). Được coi là thỏa khi tình
# huống nêu mục đích thực hiện một tội ("nhằm thực hiện tội X"): mục đích cụ thể kéo theo mục đích chung.
_GROUNDING_GENERIC_PURPOSE_TAIL = re.compile(r"\s+(?:để|nhằm)\s+thực\s+hiện\s+tội\s+phạm$")
_GROUNDING_CRIME_PURPOSE_CLAUSE = re.compile(r"^nhằm\s+thực\s+hiện\s+tội\b")
_GROUNDING_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
_GROUNDING_QUOTED = re.compile(r"[“\"]([^”\"]+)[”\"]")
_GROUNDING_FACT_PREFIX = re.compile(
    r"^(?:tình\s+huống\s*:\s*)?(?:một\s+người\s+)?"
    r"(?:(?:các\s+)?(?:tình\s+tiết|dữ\s+kiện)(?:\s+khác)?\s+đã\s+được\s+xác\s+định\s*:\s*)?"
)
_GROUNDING_UNKNOWN_CUE = re.compile(r"^(?:chưa|không)\s+(?:xác\s+định|rõ)\b")
_GROUNDING_HYPOTHETICAL_CUE = re.compile(r"^(?:giả\s+sử|nếu|trong\s+trường\s+hợp)\b")
_GROUNDING_REMOVAL_CUE = re.compile(
    r"^(?:giả\s+sử|nếu|trong\s+trường\s+hợp)\s+không\s+(?:có|xảy\s+ra)\s+"
)
_GROUNDING_NEGATIVE_CUE = re.compile(r"^đã\s+xác\s+định\s+là\s+không\s+có\s*:?\s*")
# Nhận định ghép hai hệ quả: "..., và ..." (dấu phẩy phân biệt với "và" trong tên sự kiện)
_CLAIM_PART_SPLIT = re.compile(r",\s+và\s+")
_KHOAN_CLAIM = re.compile(r"\btheo\s+khoản\s+(\d+)\s+của\s+điều\s+luật\s+quy\s+định\s+tội\s+này\b")
_FRAME_CLAIM = re.compile(r"\bkhung\s+hình\s+phạt\b")
_FRAME_EVENT = re.compile(r"^d(\d+)__k\d+_khung$")
_CONDUCT_EVENT = re.compile(r"^d(\d+)__hanh_vi$")

_FACT_GROUNDER_CACHE: dict[tuple[int, str], "QueryFactGrounder"] = {}


def _truth_value(values: list[bool]) -> str:
    if values and all(values):
        return "true"
    if not any(values):
        return "false"
    return "mixed"


def grounding_text(value: Any) -> str:
    """Chuẩn hóa NFC, chữ thường, bỏ chú thích và số hiệu điều/khoản/điểm."""

    text = unicodedata.normalize("NFC", safe_string(value)).lower()
    text = _GROUNDING_FOOTNOTE.sub(" ", text)
    text = _GROUNDING_REFERENCE.sub(" ", text)
    text = _GROUNDING_PURPOSE.sub("nhằm ", text)
    return " ".join(text.split())


def grounding_tokens(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[^\W_]+", text, flags=re.UNICODE)
        if token not in GROUNDING_STOPWORDS
        and (len(token) >= 2 or token.isdigit())
    ]


@dataclass(frozen=True)
class _GroundingProfile:
    text: str
    tokens: frozenset[str]
    numbers: frozenset[str]
    markers: frozenset[str]
    references: frozenset[tuple[str, str]]
    bigrams: frozenset[tuple[str, str]]
    token_count: int
    word_count: int
    # Cụm phải xuất hiện liền trong mệnh đề (tên tội được thay vào tên sự kiện).
    phrases: frozenset[str] = frozenset()


def _grounding_profile(text: str) -> _GroundingProfile:
    references = frozenset(
        (kind.lower(), value.lower())
        for kind, value in _GROUNDING_REF_TOKEN.findall(
            unicodedata.normalize("NFC", safe_string(text))
        )
    )
    normalized = grounding_text(text)
    tokens = frozenset(grounding_tokens(normalized))
    markers = set(tokens & GROUNDING_NEGATIONS)
    if _GROUNDING_MODAL.search(normalized):
        markers.add("có_thể")
    words = re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)
    plain = " ".join(words)
    return _GroundingProfile(
        text=plain,
        tokens=tokens,
        numbers=frozenset(token for token in tokens if token.isdigit()),
        markers=frozenset(markers),
        references=references,
        bigrams=frozenset(zip(words, words[1:])),
        token_count=len(tokens),
        word_count=len(words),
    )


def _profile_matches(
    name: _GroundingProfile,
    clause: _GroundingProfile,
    min_clause_coverage: float = 0.0,
) -> Optional[tuple[int, float, int, int, int, int]]:
    """Khóa xếp hạng nếu tên sự kiện khớp mệnh đề, ngược lại None.

    Điều kiện: cùng các từ đổi nghĩa (phủ định, "nhằm", "có thể"), mọi con số
    của tên có trong mệnh đề, và tên phủ ít nhất GROUNDING_MIN_NAME_COVERAGE số
    token. Xếp hạng ưu tiên tên giải thích được nhiều token của mệnh đề nhất,
    rồi độ phủ, rồi số hiệu điểm/khoản/điều trùng, rồi số cặp từ liền kề trùng
    (thứ tự từ), rồi tên xuất hiện nguyên văn, rồi tên ngắn hơn.
    """

    if not name.token_count or name.markers != clause.markers:
        return None
    if not name.numbers <= clause.tokens:
        return None
    # Token là âm tiết: "khủng bố" và "công bố" chung "bố". Tên tội phải khớp nguyên cụm.
    if any(f" {phrase} " not in f" {clause.text} " for phrase in name.phrases):
        return None
    shared = len(name.tokens & clause.tokens)
    coverage = shared / name.token_count
    if coverage < GROUNDING_MIN_NAME_COVERAGE:
        return None
    if clause.token_count and shared / clause.token_count < min_clause_coverage:
        return None
    contains = int(f" {name.text} " in f" {clause.text} ")
    return (
        shared,
        coverage,
        len(name.references & clause.references),
        len(name.bigrams & clause.bigrams),
        contains,
        -name.word_count,
    )


class QueryFactGrounder:
    """Ánh xạ mệnh đề của câu hỏi vào sự kiện của LegalSCM bằng tên sự kiện.

    Câu hỏi được tách thành phần tình huống, nhận định và câu hỏi. Mỗi mệnh đề
    của tình huống mang một cực tính: TRUE (dữ kiện), FALSE ("đã xác định là
    không có"), UNKNOWN ("chưa xác định/chưa rõ") hoặc HYPOTHETICAL ("giả sử
    không có ..."). Mỗi mệnh đề được gán sự kiện khớp tốt nhất trên toàn bộ
    LegalSCM: tên sự kiện phải phủ ít nhất ``GROUNDING_MIN_NAME_COVERAGE`` số
    token, chứa đủ mọi con số và trùng dấu phủ định/"có thể". Mệnh đề nêu tuổi
    được ánh xạ vào nhóm tuổi hẹp nhất chứa tuổi đó. Không đọc nhãn hay
    gold_spec của benchmark.
    """

    def __init__(
        self,
        *,
        scm: LegalSCM,
        event_names: dict[str, str],
        article_titles: Optional[dict[str, str]] = None,
        event_texts: Optional[dict[str, list[str]]] = None,
    ) -> None:
        self.scm = scm
        self.article_titles = {
            safe_string(key): safe_string(value)
            for key, value in (article_titles or {}).items()
            if safe_string(key) and safe_string(value)
        }
        self.profiles: dict[str, _GroundingProfile] = {}
        # Văn bản luật mà sự kiện được trích ra (thuộc tính `texts` của nút EVENT). Chỉ dùng khi
        # ánh xạ mệnh đề của tình huống; nhận định vẫn chỉ so với tên sự kiện.
        self.alt_profiles: dict[str, tuple[_GroundingProfile, ...]] = {}
        # Tên bỏ mục đích chung ở cuối; chỉ dùng khi tình huống nêu mục đích thực hiện một tội.
        self.purpose_free_profiles: dict[str, _GroundingProfile] = {}
        self.age_bands: dict[str, tuple[int, int]] = {}
        for event_id in sorted(scm.event_ids):
            name, profile = self._make_profile(safe_string(event_names.get(event_id)))
            if not name:
                continue
            if profile.token_count:
                self.profiles[event_id] = profile
            alternatives: list[_GroundingProfile] = []
            for text in (event_texts or {}).get(event_id, ()):
                _, alternative = self._make_profile(text)
                if (
                    alternative.token_count
                    and alternative.text != profile.text
                    and all(alternative.text != item.text for item in alternatives)
                ):
                    alternatives.append(alternative)
            if alternatives:
                self.alt_profiles[event_id] = tuple(alternatives)
            normalized = grounding_text(name)
            without_purpose = _GROUNDING_GENERIC_PURPOSE_TAIL.sub("", normalized)
            if without_purpose != normalized:
                purpose_free = _grounding_profile(without_purpose)
                if purpose_free.token_count:
                    self.purpose_free_profiles[event_id] = purpose_free
            if _GROUNDING_ACTOR_AGE.match(normalized):
                band = self._age_band(normalized)
                if band is not None:
                    self.age_bands[event_id] = band

    def _make_profile(self, text: str) -> tuple[str, _GroundingProfile]:
        """Hồ sơ so khớp của một tên hoặc văn bản; tên tội được thay vào phải khớp nguyên cụm."""

        expanded, titles = self._expand_crime_references(safe_string(text))
        profile = _grounding_profile(expanded)
        if titles:
            profile = replace(profile, phrases=frozenset(
                " ".join(re.findall(r"[^\W_]+", grounding_text(title), flags=re.UNICODE))
                for title in titles
            ))
        return expanded, profile

    def _expand_crime_references(self, name: str) -> tuple[str, list[str]]:
        """Thay "tội phạm quy định tại Điều N" bằng tên tội của Điều N; trả kèm các tên tội đã thay."""

        titles: list[str] = []

        def substitute(match: re.Match[str]) -> str:
            title = self.article_titles.get(match.group(1), "")
            if not title:
                return match.group(0)
            if title.lower().startswith("tội "):
                title = title[4:]
            titles.append(title)
            return f"tội {title}"

        return _GROUNDING_CRIME_REFERENCE.sub(substitute, name), titles

    @staticmethod
    def _age_band(name: str) -> Optional[tuple[int, int]]:
        for pattern, kind in _GROUNDING_AGE_BANDS:
            match = pattern.search(name)
            if not match:
                continue
            first = int(match.group(1))
            if kind == "range":
                return first, int(match.group(2))
            if kind == "below":
                return 0, first
            return first, 200
        return None

    # ------------------------------------------------------------------
    # Tách câu hỏi
    # ------------------------------------------------------------------

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        sentences: list[str] = []
        buffer = ""
        for piece in _GROUNDING_SENTENCE_BREAK.split(text):
            piece = piece.strip()
            if not piece:
                continue
            if buffer and piece[:1].isupper():
                sentences.append(buffer)
                buffer = piece
            else:
                buffer = f"{buffer} {piece}".strip()
        if buffer:
            sentences.append(buffer)
        return sentences

    @staticmethod
    def split_query(query: str) -> dict[str, Any]:
        text = unicodedata.normalize("NFC", safe_string(query))
        claim_marker = re.search(r"Nhận\s+định\s*:", text)
        question_marker = re.search(r"Câu\s+hỏi\s*:", text)
        scenario_marker = re.search(r"Tình\s+huống\s*:", text)
        cut = min(
            (match.start() for match in (claim_marker, question_marker) if match),
            default=len(text),
        )
        scenario = text[:cut]
        if scenario_marker and scenario_marker.start() < cut:
            scenario = text[scenario_marker.end():cut]
        claim_text = ""
        if claim_marker:
            tail = text[claim_marker.end():]
            quoted = _GROUNDING_QUOTED.search(tail)
            claim_text = (
                quoted.group(1)
                if quoted
                else re.split(r"Nhận\s+định\s+này", tail)[0]
            ).strip()
        question_text = (
            text[question_marker.end():].strip() if question_marker else ""
        )
        return {
            "scenario_found": bool(scenario_marker),
            "scenario": scenario.strip(),
            "claim_text": claim_text,
            "question_text": question_text,
        }

    def _clauses(self, scenario: str) -> list[tuple[str, str]]:
        """Trả về (cực tính, mệnh đề gốc, số thứ tự câu) cho từng mệnh đề."""

        clauses: list[tuple[str, str, int]] = []
        for index, sentence in enumerate(self._split_sentences(scenario)):
            body = sentence.strip().rstrip(".!?").strip()
            lowered = unicodedata.normalize("NFC", body).lower()
            quoted = [item.strip() for item in _GROUNDING_QUOTED.findall(body)]
            if _GROUNDING_UNKNOWN_CUE.search(lowered):
                if quoted:
                    parts = quoted
                else:
                    stripped = _GROUNDING_UNKNOWN_PREFIX.sub("", lowered)
                    parts = [_GROUNDING_UNKNOWN_SUFFIX.sub("", stripped)]
                clauses.extend(("UNKNOWN", part, index) for part in parts)
                continue
            if _GROUNDING_HYPOTHETICAL_CUE.search(lowered):
                if not _GROUNDING_REMOVAL_CUE.search(lowered):
                    clauses.append(("HYPOTHETICAL_OTHER", body, index))
                    continue
                if quoted:
                    parts = quoted
                else:
                    stripped = _GROUNDING_REMOVAL_CUE.sub("", lowered)
                    parts = [re.split(r",\s*còn\s+", stripped)[0]]
                clauses.extend(("HYPOTHETICAL", part, index) for part in parts)
                continue
            if _GROUNDING_NEGATIVE_CUE.search(lowered):
                stripped = _GROUNDING_NEGATIVE_CUE.sub("", lowered)
                parts = quoted or [part for part in stripped.split(";")]
                clauses.extend(
                    ("FALSE", part.strip(), index)
                    for part in parts
                    if part.strip()
                )
                continue
            stripped = _GROUNDING_FACT_PREFIX.sub("", lowered)
            clauses.extend(
                ("TRUE", part.strip(), index)
                for part in stripped.split(";")
                if part.strip()
            )
        return clauses

    # ------------------------------------------------------------------
    # So khớp
    # ------------------------------------------------------------------

    def best_matches(
        self,
        text: str,
        *,
        min_clause_coverage: float = 0.0,
        purpose_stated: bool = False,
    ) -> tuple[list[str], float, str]:
        """Sự kiện khớp tốt nhất với một mệnh đề: (event_ids, điểm, nguồn).

        ``min_clause_coverage`` buộc tên sự kiện giải thích được một tỉ lệ
        token của chính mệnh đề; dùng khi ghép nhiều phần thành một mệnh đề.
        ``purpose_stated``: tình huống đã nêu mục đích thực hiện một tội, nên
        mục đích chung ở cuối tên sự kiện được coi là thỏa.
        """

        normalized = grounding_text(text)
        stated_ages = [
            int(match.group(2))
            for match in _GROUNDING_STATED_AGE.finditer(normalized)
            if match.group(1) not in _GROUNDING_AGE_BOUND_WORDS
        ]
        if len(set(stated_ages)) == 1:
            age = stated_ages[0]
            bands = [
                (high - low, event_id)
                for event_id, (low, high) in self.age_bands.items()
                if low <= age < high
            ]
            if bands:
                narrowest = min(width for width, _ in bands)
                return (
                    sorted(e for width, e in bands if width == narrowest),
                    1.0,
                    "age_band",
                )
            return [], 0.0, "age_band"

        clause = _grounding_profile(text)
        if not clause.token_count:
            return [], 0.0, "no_tokens"
        best_key: Optional[tuple[Any, ...]] = None
        best: list[str] = []
        best_via_text = False
        for event_id, profile in self.profiles.items():
            key = _profile_matches(profile, clause, min_clause_coverage)
            via_text = False
            # Sự kiện khớp nếu tên hoặc một văn bản luật của nó khớp; xếp hạng theo cách khớp tốt nhất.
            alternatives = list(self.alt_profiles.get(event_id, ()))
            if purpose_stated and event_id in self.purpose_free_profiles:
                alternatives.append(self.purpose_free_profiles[event_id])
            for alternative in alternatives:
                alternative_key = _profile_matches(alternative, clause, min_clause_coverage)
                if alternative_key is not None and (key is None or alternative_key > key):
                    key, via_text = alternative_key, True
            if key is None:
                continue
            if best_key is None or key > best_key:
                best_key, best, best_via_text = key, [event_id], via_text
            elif key == best_key:
                best.append(event_id)
                best_via_text = best_via_text and via_text
        if best_key is None:
            return [], 0.0, "no_match"
        return (
            sorted(best),
            best_key[1],
            "event_alternative_text_tokens" if best_via_text else "event_name_tokens",
        )

    def ground(self, query: str) -> dict[str, Any]:
        parts = self.split_query(query)
        clauses: list[dict[str, Any]] = []
        context: dict[str, str] = {}
        conflicts: set[str] = set()
        unmatched: list[str] = []
        unknown: list[str] = []
        hypothetical_targets: list[str] = []
        unmatched_hypotheticals: list[str] = []

        raw_clauses = self._clauses(parts["scenario"])
        purpose_stated = any(
            polarity == "TRUE"
            and _GROUNDING_CRIME_PURPOSE_CLAUSE.search(grounding_text(raw))
            for polarity, raw, _ in raw_clauses
        )
        position = 0
        while position < len(raw_clauses):
            polarity, raw, sentence_index = raw_clauses[position]
            position += 1
            if polarity == "HYPOTHETICAL_OTHER":
                unmatched_hypotheticals.append(raw)
                continue
            event_ids, score, source = self.best_matches(raw, purpose_stated=purpose_stated)
            # Tên sự kiện (hoặc tên tội) có thể chứa dấu ";". Khi một phần
            # không khớp, thử ghép với các phần kế tiếp của cùng câu.
            if not event_ids and polarity in {"TRUE", "FALSE"}:
                merged = raw
                for ahead in range(position, len(raw_clauses)):
                    next_polarity, next_raw, next_sentence = raw_clauses[ahead]
                    if next_polarity != polarity or next_sentence != sentence_index:
                        break
                    merged = f"{merged}; {next_raw}"
                    # Mệnh đề ghép phải là tên của một sự kiện, không phải hai
                    # dữ kiện bị dán vào nhau.
                    merged_ids, merged_score, merged_source = self.best_matches(
                        merged,
                        min_clause_coverage=GROUNDING_MIN_NAME_COVERAGE,
                        purpose_stated=purpose_stated,
                    )
                    if merged_ids:
                        raw, event_ids, score = merged, merged_ids, merged_score
                        source = f"{merged_source}+merged_clauses"
                        position = ahead + 1
                        break
            clauses.append({
                "polarity": polarity,
                "text": raw,
                "event_ids": event_ids,
                "score": round(score, 4),
                "source": source,
            })
            if polarity == "UNKNOWN":
                unknown.append(raw)
                continue
            if polarity == "HYPOTHETICAL":
                if event_ids:
                    hypothetical_targets.extend(event_ids)
                else:
                    unmatched_hypotheticals.append(raw)
                continue
            if not event_ids:
                unmatched.append(raw)
                continue
            for event_id in event_ids:
                previous = context.get(event_id)
                if previous is not None and previous != polarity:
                    conflicts.add(event_id)
                context[event_id] = polarity

        for event_id in conflicts:
            context.pop(event_id, None)
        return {
            **parts,
            "clauses": clauses,
            "context": context,
            "crime_purpose_stated": purpose_stated,
            "conflicting_event_ids": sorted(conflicts),
            "unmatched_clauses": unmatched,
            "unknown_clauses": unknown,
            "hypothetical_targets": unique_preserve_order(hypothetical_targets),
            "unmatched_hypotheticals": unmatched_hypotheticals,
        }

    def claim_alignment(self, claim_text: str, outcome_event_id: str) -> dict[str, Any]:
        """Nhận định phải nói về đúng outcome của path.

        Outcome khớp khi tên của nó khớp nhận định và có độ phủ cao nhất trong
        mọi sự kiện khớp. Chỉ đòi "khớp" là chưa đủ: "không bị truy cứu trách
        nhiệm hình sự vì đã hết thời hiệu" cũng khớp "không áp dụng thời hiệu
        truy cứu trách nhiệm hình sự", một sự kiện có kết luận ngược lại.
        """

        if not safe_string(claim_text):
            return {"claim_present": False, "aligned": True, "coverage": None}
        # Nhận định ghép ("phải chịu TNHS và bị xử lý theo khung ...") được xét
        # cả nguyên câu lẫn từng vế.
        texts = [claim_text] + [
            part
            for part in re.split(r"\s+và\s+", claim_text)
            if part.strip() and part.strip() != claim_text.strip()
        ]
        checked: list[dict[str, Any]] = []
        for text in texts:
            referents, coverage = self._claim_referents(text, outcome_event_id)
            checked.append({
                "text": text,
                "aligned": outcome_event_id in referents,
                "outcome_coverage": round(coverage, 4),
                "best_event_ids": referents[:10],
            })
        aligned = [item for item in checked if item["aligned"]]
        chosen = aligned[0] if aligned else checked[0]
        return {
            "claim_present": True,
            "aligned": bool(aligned),
            "coverage": chosen["outcome_coverage"],
            "matched_text": chosen["text"],
            "best_event_ids": chosen["best_event_ids"],
        }

    def _claim_referents(
        self,
        text: str,
        outcome_event_id: str,
        candidates: Optional[Iterable[str]] = None,
    ) -> tuple[list[str], float]:
        """Các sự kiện mà nhận định nói tới, và độ phủ của outcome.

        Bước 1 giữ các tên giải thích được gần nhiều token của nhận định nhất
        (lệch không quá CLAIM_REFERENT_CLAUSE_TOLERANCE), để loại tên ngắn chỉ
        khớp một cụm nhỏ (ví dụ "tù chung thân"). Bước 2 chọn các tên có độ phủ
        cao nhất, để loại tên có thêm từ mà nhận định không nói (ví dụ "không áp
        dụng thời hiệu" so với "không bị truy cứu trách nhiệm hình sự"). Bước 3
        phá thế hòa bằng số token chung. ``candidates`` giới hạn tập sự kiện xét.
        """

        clause = _grounding_profile(text)
        if not clause.token_count:
            return [], 0.0
        pool = (
            self.profiles.items()
            if candidates is None
            else ((e, self.profiles[e]) for e in sorted(set(candidates)) if e in self.profiles)
        )
        # (độ phủ tên, tỉ lệ token của nhận định được giải thích, số token chung)
        scores: dict[str, tuple[float, float, int]] = {}
        for event_id, profile in pool:
            key = _profile_matches(profile, clause)
            if key is not None:
                scores[event_id] = (key[1], key[0] / clause.token_count, key[0])
        if not scores:
            return [], 0.0
        best_clause = max(value[1] for value in scores.values())
        kept = {
            event_id: value
            for event_id, value in scores.items()
            if value[1] >= best_clause - CLAIM_REFERENT_CLAUSE_TOLERANCE
        }
        best_name = max(value[0] for value in kept.values())
        kept = {
            event_id: value
            for event_id, value in kept.items()
            if value[0] >= best_name - 1e-9
        }
        # Bước 3: khi độ phủ bằng nhau, tên giải thích nhiều token hơn thắng
        # ("tội phạm rất nghiêm trọng" thắng "tội phạm nghiêm trọng").
        best_shared = max(value[2] for value in kept.values())
        referents = sorted(
            event_id for event_id, value in kept.items() if value[2] == best_shared
        )
        return referents, scores.get(outcome_event_id, (0.0, 0.0, 0))[0]

    @staticmethod
    def claim_parts(claim_text: str) -> list[str]:
        """Tách nhận định ghép nhiều hệ quả ("..., và ...") thành từng vế."""

        parts = [part.strip() for part in _CLAIM_PART_SPLIT.split(safe_string(claim_text)) if part.strip()]
        return parts or ([safe_string(claim_text)] if safe_string(claim_text) else [])

    def part_referents(self, part: str, crime_articles: Iterable[int]) -> tuple[list[str], str]:
        """Các sự kiện mà một vế của nhận định nói tới.

        Vế "phải chịu trách nhiệm hình sự theo khoản k của điều luật quy định tội này" nói về khung
        khoản k của điều luật mà hành vi trong tình huống thuộc về; tên sự kiện không chứa câu này
        nên được giải riêng. Các vế khác dùng so khớp tên sự kiện. Nhiều sự kiện trùng tên (ví dụ
        cùng mức phạt ở nhiều điều) được giữ cả; vế đúng khi một trong số đó đúng.
        """

        lowered = unicodedata.normalize("NFC", safe_string(part)).lower()
        crime_articles = set(crime_articles)
        match = _KHOAN_CLAIM.search(lowered)
        if match:
            k = int(match.group(1))
            refs = sorted(
                f"d{X}__k{k}_khung" for X in crime_articles
                if f"d{X}__k{k}_khung" in self.scm.event_ids
            )
            return refs, "khoan_of_scenario_crime"
        if _FRAME_CLAIM.search(lowered):
            # "bị xử lý theo khung hình phạt: P" nói về một khung của điều luật, không phải sự kiện
            # chung cùng chữ (ví dụ "phạt tù chung thân hoặc tử hình" của quy tắc v1).
            frames = [e for e in self.profiles if _FRAME_EVENT.match(e)]
            own = [e for e in frames if int(_FRAME_EVENT.match(e).group(1)) in crime_articles]
            for pool, source in ((own, "frame_of_scenario_crime"), (frames, "frame_event")):
                refs, _ = self._claim_referents(part, "", candidates=pool) if pool else ([], 0.0)
                if refs:
                    return refs, source
            return [], "frame_event"
        refs, _ = self._claim_referents(part, "")
        return refs, "event_name_tokens"

    @staticmethod
    def completeness(grounding: dict[str, Any]) -> tuple[bool, list[str]]:
        """Grounding chỉ dùng được khi mọi mệnh đề của tình huống đều ánh xạ được."""

        reasons: list[str] = []
        if not grounding.get("scenario_found"):
            reasons.append("Câu hỏi không có phần 'Tình huống:'.")
        if not grounding.get("context"):
            reasons.append("Không ánh xạ được dữ kiện nào.")
        if grounding.get("unmatched_clauses"):
            reasons.append(
                f"{len(grounding['unmatched_clauses'])} mệnh đề dữ kiện không ánh xạ được."
            )
        unknown_unmatched = [
            clause
            for clause in grounding.get("clauses", [])
            if clause.get("polarity") == "UNKNOWN" and not clause.get("event_ids")
        ]
        if unknown_unmatched:
            reasons.append(
                f"{len(unknown_unmatched)} dữ kiện chưa xác định không ánh xạ được."
            )
        if grounding.get("unmatched_hypotheticals"):
            reasons.append("Giả định can thiệp không ánh xạ được.")
        if grounding.get("conflicting_event_ids"):
            reasons.append("Có sự kiện vừa được khẳng định vừa bị phủ định.")
        return not reasons, reasons


def get_fact_grounder(store: "CounterfactualResourceStore") -> Optional[QueryFactGrounder]:
    scm = store.legal_scm
    if scm is None:
        return None
    key = (id(scm), str(store.graph_path))
    cached = _FACT_GROUNDER_CACHE.get(key)
    if cached is not None and cached.scm is scm:
        return cached
    event_names: dict[str, str] = {}
    event_texts: dict[str, list[str]] = {}
    article_titles: dict[str, str] = {}
    for node_id, data in store.graph.nodes(data=True):
        if safe_string(data.get("node_type")).upper() == "ARTICLE":
            article_titles[safe_string(data.get("article_id"))] = safe_string(
                data.get("article_title")
            )
            continue
        if not is_event_node(store.graph, node_id):
            continue
        event_id = event_id_from_node(store.graph, node_id)
        if event_id in scm.event_ids:
            event_names[event_id] = event_name_from_node(store.graph, node_id)
            # Graph v2 nối các văn bản nguồn bằng " || ".
            event_texts[event_id] = [
                part.strip()
                for part in safe_string(data.get("texts")).split("||")
                if part.strip()
            ]
    grounder = QueryFactGrounder(
        scm=scm,
        event_names=event_names,
        article_titles=article_titles,
        event_texts=event_texts,
    )
    _FACT_GROUNDER_CACHE.clear()
    _FACT_GROUNDER_CACHE[key] = grounder
    return grounder


# ============================================================
# LEGAL SCM STRUCTURAL VERIFICATION
# ============================================================

class StructuralCounterfactualVerifier:
    """Run LegalSCM while preserving node-deletion output as diagnostics."""

    METHOD = "legal_scm_do_intervention"

    def __init__(
        self,
        *,
        store: CounterfactualResourceStore,
        baseline_verifier: CounterfactualPathVerifier,
    ) -> None:
        self.store = store
        self.baseline_verifier = baseline_verifier

    def verify_path(
        self,
        *,
        path_id: int,
        original_path: dict[str, Any],
        max_hops: int = DEFAULT_MAX_CF_HOPS,
        max_paths: int = DEFAULT_MAX_CF_PATHS,
        max_mediators: int = DEFAULT_MAX_MEDIATORS_PER_PATH,
        run_interventions: bool = True,
        factual_context_mode: str = DEFAULT_FACTUAL_CONTEXT_MODE,
        **_: Any,
    ) -> PathVerification:
        require_implemented_factual_context(factual_context_mode)
        baseline = self.baseline_verifier.verify_path(
            path_id=path_id,
            original_path=original_path,
            max_hops=max_hops,
            max_paths=max_paths,
            max_mediators=max_mediators,
            run_interventions=run_interventions,
        )
        if factual_context_mode == FACTUAL_CONTEXT_QUERY_GROUNDED:
            return self._verify_path_query_grounded(baseline)
        summary = {
            "engine": "LegalSCM",
            "mode": STRUCTURAL_SCM_MODE,
            "factual_context": {},
            "outcome_event_id": baseline.original_outcome_event_id,
            "factual_outcome": "unknown",
            "path_rule_coverage": {},
            "interventions": [],
            "baseline": self._baseline_summary(baseline),
            "run_interventions": bool(run_interventions),
            "structural_intervention_executed": False,
            "fallback_used": False,
            "fallback_reason": "",
        }

        scm = self.store.legal_scm
        if scm is None:
            return self._fallback(
                baseline,
                summary,
                self.store.scm_load_error or "LegalSCM chưa được khởi tạo.",
            )
        if baseline.status == "CONTRADICTED":
            return self._fallback(
                baseline,
                summary,
                "Path không tạo thành chuỗi CAUSES hợp lệ trong graph.",
            )
        if len(baseline.original_event_ids) < 2:
            return self._fallback(
                baseline,
                summary,
                "Path không có đủ hai event để chạy structural inference.",
            )

        event_nodes = baseline.original_event_nodes
        event_ids = baseline.original_event_ids
        seed_event_id = event_ids[0]
        outcome_event_id = event_ids[-1]
        factual_context = {seed_event_id: EventState.TRUE}
        summary["factual_context"] = {seed_event_id: EventState.TRUE.value}
        summary["outcome_event_id"] = outcome_event_id

        try:
            factual = scm.infer(factual_context)
        except Exception as error:
            return self._fallback(
                baseline,
                summary,
                f"Factual inference lỗi: {type(error).__name__}: {error}",
            )

        coverage = self._path_rule_coverage(
            event_nodes=event_nodes,
            activated_rule_ids=set(factual.activated_rule_ids),
        )
        summary["factual_outcome"] = factual.state_of(
            outcome_event_id
        ).value
        summary["factual_states"] = {
            event_id: factual.state_of(event_id).value
            for event_id in event_ids
        }
        summary["factual_iterations"] = factual.iterations
        summary["factual_conflicting_event_ids"] = [
            event_id
            for event_id in factual.conflicting_event_ids
            if event_id in set(event_ids)
        ]
        summary["path_rule_coverage"] = coverage

        factual_path_supported = (
            factual.state_of(outcome_event_id) is EventState.TRUE
            and bool(coverage.get("all_hops_covered"))
            and not summary["factual_conflicting_event_ids"]
        )

        # STANDARD_CAUSAL chỉ cần factual validation. Không giữ mediator
        # diagnostics từ baseline và tuyệt đối không gọi scm.counterfactual().
        if not run_interventions:
            baseline.intervention_type = "LEGAL_SCM_FACTUAL_VALIDATION"
            baseline.mediator_interventions = []
            baseline.counterfactual_summary = summary
            if factual_path_supported:
                baseline.status = "SUPPORTED"
                baseline.consistency_score = clamp(
                    max(0.52, baseline.original_path_score)
                )
                baseline.explanation = (
                    "LegalSCM xác nhận factual outcome=TRUE và rule mechanism "
                    "phủ đủ các hop; route không yêu cầu do-intervention."
                )
            else:
                baseline.status = "UNRESOLVED"
                baseline.consistency_score = UNRESOLVED_BASE_SCORE
                baseline.explanation = (
                    "LegalSCM chưa xác nhận đầy đủ factual outcome, rule "
                    "coverage hoặc trạng thái không xung đột; không chạy do()."
                )
            return baseline

        if len(event_ids) == 2:
            baseline.intervention_type = "LEGAL_SCM_FACTUAL_VALIDATION"
            baseline.counterfactual_summary = summary
            if factual_path_supported:
                baseline.status = "SUPPORTED"
                baseline.consistency_score = clamp(
                    max(
                        DIRECT_PATH_SUPPORT_SCORE,
                        baseline.original_path_score,
                    )
                )
                baseline.explanation = (
                    "LegalSCM kích hoạt rule mechanism của path một hop và "
                    "suy ra factual outcome=TRUE; không có mediator để do-intervention."
                )
            else:
                baseline.status = "UNRESOLVED"
                baseline.consistency_score = UNRESOLVED_BASE_SCORE
                baseline.explanation = (
                    "Graph có direct edge nhưng LegalSCM không xác nhận được "
                    "factual outcome hoặc rule mechanism của hop."
                )
            return baseline

        baseline_by_mediator = {
            safe_string(item.get("mediator_event_id")): item
            for item in baseline.mediator_interventions
            if isinstance(item, dict)
        }
        mediator_ids = event_ids[1:-1][:max_mediators]
        mediator_nodes = event_nodes[1:-1][:max_mediators]

        if not factual_path_supported:
            baseline.intervention_type = "LEGAL_SCM_DO_INTERVENTION"
            baseline.status = "UNRESOLVED"
            baseline.consistency_score = UNRESOLVED_BASE_SCORE
            baseline.explanation = (
                "LegalSCM không xác nhận được factual chain trước intervention; "
                "không gán nhãn necessity từ topology đơn thuần."
            )
            baseline.mediator_interventions = [
                asdict(
                    self._unresolved_intervention(
                        mediator_index=index,
                        mediator_node=mediator_node,
                        mediator_id=mediator_id,
                        baseline_item=baseline_by_mediator.get(
                            mediator_id,
                            {},
                        ),
                        factual=factual,
                        outcome_event_id=outcome_event_id,
                        explanation=(
                            "Factual outcome/rule coverage không đủ để thực hiện "
                            "structural necessity test."
                        ),
                    )
                )
                for index, (mediator_node, mediator_id) in enumerate(
                    zip(mediator_nodes, mediator_ids),
                    start=1,
                )
            ]
            summary["interventions"] = [
                self._compact_intervention(item)
                for item in baseline.mediator_interventions
            ]
            baseline.counterfactual_summary = summary
            return baseline

        structural_interventions: list[MediatorIntervention] = []
        for mediator_index, (mediator_node, mediator_id) in enumerate(
            zip(mediator_nodes, mediator_ids),
            start=1,
        ):
            baseline_item = baseline_by_mediator.get(mediator_id, {})
            summary["structural_intervention_executed"] = True
            try:
                result = scm.counterfactual(
                    factual_context,
                    interventions={mediator_id: EventState.FALSE},
                    outcome_event_id=outcome_event_id,
                    recompute_endogenous_context=False,
                    recompute_outcome=True,
                )
                intervention = self._from_scm_result(
                    mediator_index=mediator_index,
                    mediator_node=mediator_node,
                    mediator_id=mediator_id,
                    baseline_item=baseline_item,
                    result=result,
                )
            except Exception as error:
                intervention = self._unresolved_intervention(
                    mediator_index=mediator_index,
                    mediator_node=mediator_node,
                    mediator_id=mediator_id,
                    baseline_item=baseline_item,
                    factual=factual,
                    outcome_event_id=outcome_event_id,
                    explanation=(
                        "LegalSCM intervention lỗi: "
                        f"{type(error).__name__}: {error}"
                    ),
                )
            structural_interventions.append(intervention)

        if not structural_interventions:
            return self._fallback(
                baseline,
                summary,
                "Không xác định được mediator để chạy LegalSCM.",
            )

        baseline.intervention_type = "LEGAL_SCM_DO_INTERVENTION"
        baseline.mediator_interventions = [
            asdict(item) for item in structural_interventions
        ]
        baseline.status = "SUPPORTED"
        average_necessity = sum(
            item.necessity_score for item in structural_interventions
        ) / len(structural_interventions)
        baseline.consistency_score = clamp(
            max(
                0.52,
                0.55 * average_necessity
                + 0.45 * baseline.original_path_score,
            )
        )

        counts = {
            status: sum(
                item.intervention_status == status
                for item in structural_interventions
            )
            for status in ("NECESSARY", "NON_NECESSARY", "UNRESOLVED")
        }
        baseline.explanation = (
            "Factual path được LegalSCM xác nhận; hard do-intervention cho thấy "
            f"{counts['NECESSARY']} mediator cần thiết, "
            f"{counts['NON_NECESSARY']} không cần thiết và "
            f"{counts['UNRESOLVED']} chưa xác định."
        )
        summary["interventions"] = [
            self._compact_intervention(item)
            for item in baseline.mediator_interventions
        ]
        baseline.counterfactual_summary = summary
        return baseline

    # ------------------------------------------------------------------
    # query_grounded: đánh giá nhận định trong các thế giới dựng từ câu hỏi
    # ------------------------------------------------------------------

    def _verify_path_query_grounded(self, baseline: PathVerification) -> PathVerification:
        """Đánh giá nhận định của câu hỏi bằng LegalSCM, neo vào đường của Bước 3.

        1. Ánh xạ tình huống thành dữ kiện TRUE/FALSE, dữ kiện chưa xác định và giả định can thiệp.
        2. Duyệt mọi cách gán TRUE/FALSE cho dữ kiện chưa xác định; mỗi cách gán là một thế giới.
           Có giả định "không có X" thì đánh giá trong thế giới sau do(X = FALSE).
        3. Nhận định đúng ở mọi thế giới -> SUPPORTED; sai ở mọi thế giới -> REJECT_DIRECT_CLAIM;
           phụ thuộc dữ kiện chưa xác định -> UNCERTAIN. Câu hỏi mở: hệ quả của đường phải đúng.
        4. Chỉ kết luận khi ánh xạ đủ mọi mệnh đề và nhận định được neo vào đường của Bước 3
           (xem ``_claim_anchor``). Ngược lại đánh dấu fallback để cổng commit không chấp nhận.
        """

        scm = self.store.legal_scm
        outcome = baseline.original_outcome_event_id
        summary: dict[str, Any] = {
            "engine": "LegalSCM",
            "mode": STRUCTURAL_SCM_MODE,
            "factual_context_mode": FACTUAL_CONTEXT_QUERY_GROUNDED,
            "query_grounding_version": QUERY_GROUNDING_VERSION,
            "outcome_event_id": outcome,
            "baseline": self._baseline_summary(baseline),
            "structural_intervention_executed": False,
            "fallback_used": False,
            "fallback_reason": "",
        }
        baseline.intervention_type = "LEGAL_SCM_QUERY_GROUNDED"
        baseline.mediator_interventions = []
        if scm is None:
            return self._qg_unresolved(baseline, summary, self.store.scm_load_error or "LegalSCM chưa được khởi tạo.")
        if baseline.status == "CONTRADICTED" or not baseline.original_event_ids:
            return self._qg_unresolved(baseline, summary, "Đường của Bước 3 không tạo thành chuỗi CAUSES hợp lệ.")

        grounder = get_fact_grounder(self.store)
        grounding = grounder.ground(safe_string(self.store.retrieval_result.get("query")))
        complete, reasons = grounder.completeness(grounding)
        groups: list[tuple[str, ...]] = []
        for clause in grounding["clauses"]:
            if clause["polarity"] == "UNKNOWN" and clause["event_ids"]:
                group = tuple(sorted(clause["event_ids"]))
                if group not in groups:
                    groups.append(group)
        context = {e: (EventState.TRUE if s == "TRUE" else EventState.FALSE)
                   for e, s in grounding["context"].items()}
        interventions = {e: EventState.FALSE for e in grounding["hypothetical_targets"]}
        stated_and_unknown = sorted({e for g in groups for e in g} & set(context))
        if stated_and_unknown:
            complete = False
            reasons.append("Có dữ kiện vừa được nêu là đã xác định vừa là chưa xác định.")
        if len(groups) > QUERY_GROUNDED_MAX_UNKNOWN:
            complete = False
            reasons.append(f"Quá {QUERY_GROUNDED_MAX_UNKNOWN} dữ kiện chưa xác định.")
        summary["grounding"] = {
            "complete": complete,
            "reasons": reasons,
            "clauses": grounding["clauses"],
            "conflicting_event_ids": grounding["conflicting_event_ids"],
        }
        summary["factual_context"] = {e: s.value for e, s in context.items()}
        summary["unknown_event_groups"] = [list(g) for g in groups]
        summary["interventions"] = {e: EventState.FALSE.value for e in interventions}
        if not complete:
            return self._qg_unresolved(baseline, summary, "; ".join(reasons))

        worlds = []
        try:
            for mask in range(2 ** len(groups)):
                world_context = dict(context)
                assignment = {}
                for index, group in enumerate(groups):
                    state = EventState.TRUE if mask >> index & 1 else EventState.FALSE
                    for event_id in group:
                        world_context[event_id] = state
                    assignment["|".join(group)] = state.value
                factual = scm.infer(world_context)
                world = scm.infer(world_context, interventions=interventions) if interventions else factual
                worlds.append((assignment, factual, world))
        except Exception as error:  # noqa: BLE001
            return self._qg_unresolved(baseline, summary, f"Suy luận LegalSCM lỗi: {type(error).__name__}: {error}")
        summary["structural_intervention_executed"] = bool(interventions)

        crime_articles = sorted({
            int(m.group(1))
            for event_id, state in worlds[0][1].states.items()
            if state is EventState.TRUE
            for m in [_CONDUCT_EVENT.match(event_id)] if m
        })
        parts = grounder.claim_parts(grounding["claim_text"])
        part_refs = [(part, *grounder.part_referents(part, crime_articles)) for part in parts]
        path_events = set(baseline.original_event_ids)
        referents = sorted({r for _, refs, _ in part_refs for r in refs})
        if parts:
            anchor_level, anchors = self._claim_anchor(referents, path_events, worlds)
        else:
            anchor_level, anchors = "outcome", [outcome]
        summary["claim"] = {
            "present": bool(parts),
            "text": grounding["claim_text"],
            "question_text": grounding["question_text"],
            "crime_articles": crime_articles,
            "parts": [{"text": p, "referents": refs[:20], "source": src} for p, refs, src in part_refs],
            "anchored_on_path": bool(anchors),
            "anchor_level": anchor_level,
            "anchor_event_ids": anchors[:20],
        }

        def holds(result: Any) -> bool:
            if parts:
                return all(any(result.state_of(r) is EventState.TRUE for r in refs) for _, refs, _ in part_refs)
            return result.state_of(outcome) is EventState.TRUE

        values = [holds(world) for _, _, world in worlds]
        factual_values = [holds(factual) for _, factual, _ in worlds]
        relevant = set(referents) | path_events | {outcome}
        conflicts = sorted({e for _, factual, world in worlds
                            for e in (*factual.conflicting_event_ids, *world.conflicting_event_ids)} & relevant)
        summary["worlds"] = [{"assignment": a, "claim_holds": v, "factual_claim_holds": fv}
                             for (a, _, _), v, fv in zip(worlds, values, factual_values)]
        summary["world_conflicts"] = conflicts
        summary["claim_value"] = _truth_value(values)
        summary["factual_claim_value"] = _truth_value(factual_values)
        summary["factual_outcome"] = worlds[0][1].state_of(outcome).value
        summary["path_rule_coverage"] = self._path_rule_coverage(
            event_nodes=baseline.original_event_nodes,
            activated_rule_ids=set(worlds[0][2].activated_rule_ids),
        )
        # Câu hỏi mở chỉ được kết luận khi hệ quả của đường chính đúng ở mọi thế giới: đường chính
        # có thể không phải đáp án, nên "đúng ở một số thế giới" không đủ để trả lời UNCERTAIN.
        if all(values):
            decision = "SUPPORTED"
        elif not parts:
            decision = ""
        elif not any(values):
            decision = "REJECT_DIRECT_CLAIM"
        else:
            decision = "UNCERTAIN"
        summary["decision"] = decision
        summary["uncertain_from_unknown_facts"] = decision == "UNCERTAIN"

        if parts and any(not refs for _, refs, _ in part_refs):
            return self._qg_unresolved(baseline, summary, "Không xác định được sự kiện mà nhận định nói tới.")
        if conflicts:
            return self._qg_unresolved(baseline, summary, "Thế giới suy luận có sự kiện xung đột trạng thái.")
        if not anchors:
            return self._qg_unresolved(baseline, summary, "Nhận định không được neo vào đường chính của Bước 3.")
        if not decision:
            return self._qg_unresolved(baseline, summary, "Hệ quả của đường chính không đúng trong tình huống của câu hỏi mở.")

        baseline.status = "SUPPORTED"
        baseline.consistency_score = (QUERY_GROUNDED_UNCERTAIN_SCORE if decision == "UNCERTAIN"
                                      else QUERY_GROUNDED_DECISION_SCORE)
        where = f"{len(worlds)} thế giới dựng từ dữ kiện của câu hỏi" + (
            f" sau do({', '.join(sorted(interventions))} = FALSE)" if interventions else ""
        )
        if not parts:
            verdict = f"Hệ quả của đường chính đúng trong cả {where}."
        elif decision == "SUPPORTED":
            verdict = f"Nhận định đúng trong cả {where}."
        elif decision == "REJECT_DIRECT_CLAIM":
            verdict = f"Nhận định sai trong cả {where}."
        else:
            verdict = (f"Nhận định đúng ở {sum(values)} trong {where}; "
                       "kết luận phụ thuộc dữ kiện được nêu là chưa xác định.")
        baseline.explanation = f"LegalSCM (query_grounded): {verdict}"
        baseline.counterfactual_summary = summary
        return baseline

    def _qg_unresolved(self, baseline: PathVerification, summary: dict[str, Any], reason: str) -> PathVerification:
        baseline.status = "UNRESOLVED"
        baseline.consistency_score = UNRESOLVED_BASE_SCORE
        return self._fallback(baseline, summary, reason)

    def _claim_anchor(
        self,
        referents: Iterable[str],
        path_events: set[str],
        worlds: list[tuple[dict[str, str], Any, Any]],
    ) -> tuple[str, list[str]]:
        """Nhận định có được neo vào đường của Bước 3 không, và neo ở mức nào.

        - ``event``: đường chứa chính sự kiện mà nhận định nói tới.
        - ``mechanism``: đường chứa một điều kiện hoặc ngoại lệ của quy tắc tạo ra sự kiện đó.
        - ``provision``: đường chứa một sự kiện đúng trong tình huống, do quy tắc của cùng điều
          luật tạo ra (ví dụ đường dẫn tới khung khoản 3 khi nhận định nói về khung khoản 1, hay tới
          thời hiệu 15 năm khi nhận định nói thời hiệu 20 năm).

        Neo bảo đảm quyết định của Bước 4 dựa trên đường mà Bước 3 truy xuất được: nhận định sai
        thì đường bằng chứng thường dẫn tới hệ quả đúng cạnh tranh, không chứa sự kiện bị bác bỏ.
        """

        scm = self.store.legal_scm
        referents = set(referents)
        on_path = sorted(referents & path_events)
        if on_path:
            return "event", on_path
        producing = [rule for event_id in referents for rule in scm.rules_by_effect.get(event_id, ())]
        mechanism = {literal.event_id for rule in producing for literal in (*rule.conditions, *rule.exceptions)}
        hits = sorted(mechanism & path_events)
        if hits:
            return "mechanism", hits
        claim_articles = {safe_string(rule.article_id) for rule in producing}
        realized = {
            event_id
            for event_id in path_events
            if any(result.state_of(event_id) is EventState.TRUE
                   for _, factual, world in worlds for result in (factual, world))
        }
        hits = sorted(
            event_id
            for event_id in realized
            if claim_articles & {safe_string(rule.article_id) for rule in scm.rules_by_effect.get(event_id, ())}
        )
        if hits:
            return "provision", hits
        return "", []

    def _path_rule_coverage(
        self,
        *,
        event_nodes: list[str],
        activated_rule_ids: set[str],
    ) -> dict[str, Any]:
        scm = self.store.legal_scm
        per_hop: list[dict[str, Any]] = []
        all_expected: list[str] = []
        all_activated: list[str] = []
        all_missing: list[str] = []

        for hop, (source, target) in enumerate(
            zip(event_nodes[:-1], event_nodes[1:]),
            start=1,
        ):
            edge = self.store.causal_event_graph[source][target]
            expected = ensure_string_list(edge.get("rule_ids"))
            known = [
                rule_id
                for rule_id in expected
                if scm is not None and rule_id in scm.rule_by_id
            ]
            missing = [
                rule_id
                for rule_id in expected
                if scm is None or rule_id not in scm.rule_by_id
            ]
            activated = [
                rule_id for rule_id in known if rule_id in activated_rule_ids
            ]
            per_hop.append({
                "hop": hop,
                "source_event_id": event_id_from_node(
                    self.store.graph,
                    source,
                ),
                "target_event_id": event_id_from_node(
                    self.store.graph,
                    target,
                ),
                "expected_rule_ids": expected,
                "activated_rule_ids": activated,
                "missing_rule_ids": missing,
                "covered": bool(activated),
            })
            all_expected.extend(expected)
            all_activated.extend(activated)
            all_missing.extend(missing)

        return {
            "all_hops_covered": bool(per_hop)
            and all(item["covered"] for item in per_hop),
            "expected_rule_ids": unique_preserve_order(all_expected),
            "activated_rule_ids": unique_preserve_order(all_activated),
            "missing_rule_ids": unique_preserve_order(all_missing),
            "per_hop": per_hop,
        }

    def _from_scm_result(
        self,
        *,
        mediator_index: int,
        mediator_node: str,
        mediator_id: str,
        baseline_item: dict[str, Any],
        result: Any,
    ) -> MediatorIntervention:
        factual_mediator = result.factual.state_of(mediator_id)
        factual_outcome = result.factual_outcome
        counterfactual_outcome = result.counterfactual_outcome

        if (
            result.status is CounterfactualStatus.NECESSARY
            and factual_mediator is EventState.TRUE
            and factual_outcome is EventState.TRUE
            and counterfactual_outcome is EventState.FALSE
        ):
            status = "NECESSARY"
            necessity_score = NECESSARY_MEDIATOR_SCORE
            explanation = (
                "LegalSCM: do(mediator=FALSE) làm outcome đổi TRUE→FALSE."
            )
        elif (
            result.status is CounterfactualStatus.NON_NECESSARY
            and factual_mediator is EventState.TRUE
            and factual_outcome is EventState.TRUE
            and counterfactual_outcome is EventState.TRUE
        ):
            status = "NON_NECESSARY"
            necessity_score = NON_NECESSARY_SCORE
            explanation = (
                "LegalSCM: sau do(mediator=FALSE), outcome vẫn TRUE nhờ "
                "mechanism khác đang hoạt động."
            )
        else:
            status = "UNRESOLVED"
            necessity_score = UNRESOLVED_BASE_SCORE
            explanation = (
                "LegalSCM không đủ điều kiện gán necessity: "
                f"status={result.status.value}, "
                f"mediator={factual_mediator.value}, "
                f"outcome={factual_outcome.value}→{counterfactual_outcome.value}."
            )

        return MediatorIntervention(
            mediator_index=mediator_index,
            mediator_event_node=mediator_node,
            mediator_event_id=mediator_id,
            mediator_event_name=event_name_from_node(
                self.store.graph,
                mediator_node,
            ),
            removed_nodes=[],
            alternative_paths=list(
                baseline_item.get("alternative_paths") or []
            ),
            best_alternative_path_score=safe_float(
                baseline_item.get("best_alternative_path_score")
            ),
            intervention_status=status,
            necessity_score=necessity_score,
            explanation=explanation,
            verification_method=self.METHOD,
            intervention_assignment={mediator_id: EventState.FALSE.value},
            structural_status=result.status.value,
            factual_mediator_state=factual_mediator.value,
            factual_outcome=factual_outcome.value,
            counterfactual_outcome=counterfactual_outcome.value,
            outcome_changed=result.outcome_changed,
            disabled_rule_ids=list(result.disabled_rule_ids),
            newly_activated_rule_ids=list(result.newly_activated_rule_ids),
            alternative_outcome_rule_ids=list(
                result.alternative_outcome_rule_ids
            ),
            recomputed_context_event_ids=list(
                result.recomputed_context_event_ids
            ),
        )

    def _unresolved_intervention(
        self,
        *,
        mediator_index: int,
        mediator_node: str,
        mediator_id: str,
        baseline_item: dict[str, Any],
        factual: Any,
        outcome_event_id: str,
        explanation: str,
    ) -> MediatorIntervention:
        return MediatorIntervention(
            mediator_index=mediator_index,
            mediator_event_node=mediator_node,
            mediator_event_id=mediator_id,
            mediator_event_name=event_name_from_node(
                self.store.graph,
                mediator_node,
            ),
            removed_nodes=[],
            alternative_paths=list(
                baseline_item.get("alternative_paths") or []
            ),
            best_alternative_path_score=safe_float(
                baseline_item.get("best_alternative_path_score")
            ),
            intervention_status="UNRESOLVED",
            necessity_score=UNRESOLVED_BASE_SCORE,
            explanation=explanation,
            verification_method=self.METHOD,
            intervention_assignment={mediator_id: EventState.FALSE.value},
            structural_status=CounterfactualStatus.INDETERMINATE.value,
            factual_mediator_state=factual.state_of(mediator_id).value,
            factual_outcome=factual.state_of(outcome_event_id).value,
            counterfactual_outcome=EventState.UNKNOWN.value,
        )

    @staticmethod
    def _compact_intervention(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "mediator_event_id": safe_string(item.get("mediator_event_id")),
            "assignment": dict(item.get("intervention_assignment") or {}),
            "status": safe_string(item.get("structural_status")),
            "mapped_status": safe_string(item.get("intervention_status")),
            "factual_mediator_state": safe_string(
                item.get("factual_mediator_state")
            ),
            "factual_outcome": safe_string(item.get("factual_outcome")),
            "counterfactual_outcome": safe_string(
                item.get("counterfactual_outcome")
            ),
            "outcome_changed": item.get("outcome_changed"),
            "disabled_rule_ids": list(item.get("disabled_rule_ids") or []),
            "newly_activated_rule_ids": list(
                item.get("newly_activated_rule_ids") or []
            ),
            "alternative_outcome_rule_ids": list(
                item.get("alternative_outcome_rule_ids") or []
            ),
        }

    @staticmethod
    def _baseline_summary(baseline: PathVerification) -> dict[str, Any]:
        return {
            "method": "node_deletion_reachability",
            "path_status": baseline.status,
            "interventions": [
                {
                    "mediator_event_id": safe_string(
                        item.get("mediator_event_id")
                    ),
                    "status": safe_string(
                        item.get("intervention_status")
                    ),
                    "alternative_path_count": len(
                        item.get("alternative_paths") or []
                    ),
                    "best_alternative_path_score": safe_float(
                        item.get("best_alternative_path_score")
                    ),
                }
                for item in baseline.mediator_interventions
                if isinstance(item, dict)
            ],
        }

    @staticmethod
    def _fallback(
        baseline: PathVerification,
        summary: dict[str, Any],
        reason: str,
    ) -> PathVerification:
        summary["fallback_used"] = True
        summary["fallback_reason"] = reason
        baseline.counterfactual_summary = summary
        baseline.explanation = (
            baseline.explanation
            + " Structural SCM fallback: "
            + reason
        ).strip()
        return baseline


# ============================================================
# EVIDENCE VERIFICATION
# ============================================================

class EvidenceVerifier:
    def __init__(self, store: CounterfactualResourceStore) -> None:
        self.store = store

    def verify_all(
        self,
        *,
        path_verifications: list[PathVerification],
        keep_threshold: float,
        reject_threshold: float,
        verified_top_k: int,
    ) -> tuple[list[EvidenceVerification], list[EvidenceVerification], list[EvidenceVerification]]:
        verified: list[EvidenceVerification] = []
        uncertain: list[EvidenceVerification] = []
        removed: list[EvidenceVerification] = []

        for index, evidence in enumerate(self.store.retrieval_result.get("evidence", []), start=1):
            result = self._verify_one(index, evidence, path_verifications, keep_threshold, reject_threshold)
            if result.decision == "KEEP":
                verified.append(result)
            elif result.decision == "REMOVE":
                removed.append(result)
            else:
                uncertain.append(result)

        verified.sort(key=lambda item: item.verification_score, reverse=True)
        uncertain.sort(key=lambda item: item.verification_score, reverse=True)
        removed.sort(key=lambda item: item.verification_score)
        return verified[:verified_top_k], uncertain, removed

    def _verify_one(
        self,
        rank: int,
        evidence: dict[str, Any],
        paths: list[PathVerification],
        keep_threshold: float,
        reject_threshold: float,
    ) -> EvidenceVerification:
        rule_id = safe_string(evidence.get("rule_id"))
        related = [p for p in paths if rule_id and rule_id in p.original_rule_ids]
        if not related:
            raw_path_ids = {safe_int(x, -1) for x in ensure_string_list(evidence.get("path_ids"))}
            related = [p for p in paths if p.original_path_id in raw_path_ids]

        supported = [p.original_path_id for p in related if p.status == "SUPPORTED"]
        contradicted = [p.original_path_id for p in related if p.status == "CONTRADICTED"]
        unresolved = [p.original_path_id for p in related if p.status == "UNRESOLVED"]

        path_support = (
            sum(p.original_path_score for p in related) / len(related)
            if related else safe_float(evidence.get("path_score", evidence.get("graph_score")), 0.0)
        )
        cf_support = (
            sum(p.consistency_score for p in related) / len(related)
            if related else UNRESOLVED_BASE_SCORE
        )
        semantic = safe_float(evidence.get("semantic_score", evidence.get("similarity_score")), 0.0)
        graph_score = safe_float(evidence.get("graph_score", evidence.get("causal_score")), 0.0)
        original_final = safe_float(evidence.get("final_score", evidence.get("evidence_score")), 0.0)

        score = clamp(
            PATH_SUPPORT_WEIGHT * path_support
            + COUNTERFACTUAL_SUPPORT_WEIGHT * cf_support
            + SEMANTIC_EVIDENCE_WEIGHT * semantic
            + GRAPH_EVIDENCE_WEIGHT * graph_score
        )

        reasons: list[str] = []
        if related and len(contradicted) / len(related) >= 0.5:
            decision = "REMOVE"
            reasons.append("Ít nhất một nửa path liên quan bị CONTRADICTED.")
        elif supported and score >= keep_threshold:
            decision = "KEEP"
            reasons.append("Có path SUPPORTED và verification score đạt keep threshold.")
        elif score < reject_threshold and not supported:
            decision = "REMOVE"
            reasons.append("Verification score thấp hơn reject threshold và không có path SUPPORTED.")
        else:
            decision = "UNCERTAIN"
            reasons.append("Chưa đủ điều kiện KEEP hoặc REMOVE.")

        if not related:
            reasons.append("Evidence không ánh xạ được tới causal path bằng rule_id/path_ids.")

        return EvidenceVerification(
            original_rank=safe_int(evidence.get("rank"), rank),
            rule_id=rule_id,
            article_id=safe_string(evidence.get("article_id")),
            original_final_score=original_final,
            semantic_score=semantic,
            graph_score=graph_score,
            path_support_score=path_support,
            counterfactual_support_score=cf_support,
            verification_score=score,
            decision=decision,
            verified_path_ids=supported,
            rejected_path_ids=contradicted,
            unresolved_path_ids=unresolved,
            reasons=reasons,
            original_evidence=evidence,
        )


# ============================================================
# PRIMARY PATH SELECTION + QUERY-AWARE CLAIM VERIFICATION
# ============================================================

class PrimaryPathSelector:
    """Bảo toàn Step-3 path 0 trừ khi policy cho phép switch an toàn."""

    def __init__(
        self,
        store: CounterfactualResourceStore,
    ) -> None:
        self.store = store

    @staticmethod
    def _selection_score(
        item: PathVerification,
        target_hops: int,
    ) -> float:
        status_score = {
            "SUPPORTED": 1.0,
            "UNRESOLVED": 0.5,
            "CONTRADICTED": 0.0,
        }.get(item.status, 0.0)
        return clamp(
            0.50 * status_score
            + 0.30 * item.consistency_score
            + 0.15 * item.original_path_score
            + 0.05 * float(item.original_hop_count == target_hops)
        )

    def select(
        self,
        path_results: list[PathVerification],
        *,
        target_hops: int = DEFAULT_TARGET_HOPS,
        top_k: int = 1,
        allow_path_switch: bool = False,
        switch_margin: float = 0.05,
        preferred_path_id: int = 0,
    ) -> list[int]:
        if not path_results:
            return []

        by_id = {
            item.original_path_id: item
            for item in path_results
        }
        preferred = by_id.get(preferred_path_id)

        def rank_key(item: PathVerification) -> tuple[float, float, float, int]:
            return (
                self._selection_score(item, target_hops),
                item.consistency_score,
                item.original_path_score,
                -item.original_path_id,
            )

        # Step 3 đã xếp hạng path 0. Khi rerank bị tắt, giữ path này
        # tuyệt đối để verdict Step 4 và context của runner không lệch nhau.
        if preferred is not None and not allow_path_switch:
            return [preferred.original_path_id]

        if preferred is not None:
            candidates = [
                item
                for item in path_results
                if (
                    item.original_path_id != preferred.original_path_id
                    and item.status == "SUPPORTED"
                )
            ]
            if candidates:
                best = max(candidates, key=rank_key)
                improvement = (
                    self._selection_score(best, target_hops)
                    - self._selection_score(preferred, target_hops)
                )
                # Khi caller đã bật rerank, một contradicted preferred path có
                # thể được thay ngay; các trạng thái khác vẫn cần đủ margin.
                if (
                    preferred.status == "CONTRADICTED"
                    or improvement >= max(0.0, switch_margin)
                ):
                    return [best.original_path_id]
            return [preferred.original_path_id]

        # Chỉ dùng deterministic supported fallback khi retrieval không có
        # path 0; không tự đổi endpoint nếu path 0 thực sự tồn tại.
        supported = [
            item for item in path_results if item.status == "SUPPORTED"
        ]
        if supported:
            return [max(supported, key=rank_key).original_path_id]

        deterministic = min(
            path_results,
            key=lambda item: item.original_path_id,
        )
        return [deterministic.original_path_id]


class QueryAwareClaimVerifier:
    """Đánh giá claim của câu hỏi dựa trên primary path và intervention.

    Đây là tầng còn thiếu trong bản cũ. Path verification chỉ trả lời
    “chuỗi edge có hợp lệ không”; lớp này trả lời phát biểu cụ thể trong query.
    """

    INTENT_DETECTION_VERSION = "2.1-omittable-mediator-polarity"

    DIRECT_TERMS = (
        "trực tiếp",
        "không qua trung gian",
        "không cần qua",
        "ngay lập tức dẫn",
    )
    REMOVE_TERMS = (
        "nếu loại bỏ",
        "nếu loại",
        "nếu bỏ",
        "khi loại bỏ",
        "khi bỏ",
        "nếu không có",
        "khi không có",
        "giả sử không có",
        "trong trường hợp không có",
        "nếu không xảy ra",
    )
    REMOVE_PATTERNS = (
        r"\b(?:nếu|khi|giả sử)\s+(?:loại\s+bỏ|loại|bỏ)\b",
        r"\b(?:nếu|khi|giả sử|trong\s+trường\s+hợp)\s+không\s+có\b",
        # Match “Nếu M không xảy ra ...” nhưng không match
        # “Nếu A thì Y không xảy ra ...”.
        r"\b(?:nếu|giả\s+sử)\s+(?:(?!\bthì\b).){1,160}?\bkhông\s+(?:xảy\s+ra|tồn\s+tại|hiện\s+diện|được\s+thực\s+hiện)\b",
        r"\bdo\s*\([^)]*=\s*(?:false|0)\s*\)",
    )
    REMAINS_TERMS = (
        "vẫn xảy ra",
        "vẫn dẫn đến",
        "vẫn xuất hiện",
        "vẫn có",
        "có còn xảy ra",
        "tiếp tục xảy ra",
    )
    DISAPPEARS_TERMS = (
        "không còn xảy ra",
        "không còn dẫn đến",
        "không xảy ra nữa",
        "sẽ không xảy ra",
        "biến mất",
        "chấm dứt",
    )
    NECESSITY_CLAIM_TERMS = (
        "có cần thiết",
        "có thực sự cần thiết",
        "có bắt buộc",
        "có phải là điều kiện",
        "có phải là mắt xích",
        "là điều kiện cần thiết",
        "là điều kiện bắt buộc",
        "là mắt xích bắt buộc",
        "là mắt xích duy nhất",
        "điều kiện duy nhất để",
        "không thể thiếu để",
    )
    NECESSITY_CLAIM_PATTERNS = (
        r"\bcó\s+(?:thực\s+sự\s+)?(?:cần\s+thiết|bắt\s+buộc)\b",
        r"\bcó\s+phải\s+(?:là\s+)?[^?.!]{0,120}\b(?:điều\s+kiện|mắt\s+xích)\b[^?.!]{0,80}\b(?:cần\s+thiết|bắt\s+buộc|duy\s+nhất)\b",
        r"\blà\s+(?:một\s+)?(?:điều\s+kiện|mắt\s+xích)\s+(?:cần\s+thiết|bắt\s+buộc|duy\s+nhất)\b",
        r"\b(?:điều\s+kiện|mắt\s+xích)\s+duy\s+nhất\b",
        r"\bkhông\s+thể\s+thiếu\s+để\b",
    )
    OMITTABLE_CLAIM_TERMS = (
        "có thể bỏ qua",
        "có thể loại bỏ",
        "có thể không cần",
        "có thể thiếu",
    )
    OMITTABLE_CLAIM_PATTERNS = (
        r"\b(?:có\s+thể|liệu\s+có\s+thể|liệu)\s+(?:bỏ\s+qua|loại\s+bỏ)\b",
        r"\bcó\s+thể\s+không\s+cần(?:\s+có)?\b",
    )
    EXPLICIT_COUNTERFACTUAL_TERMS = (
        "phản thực tế",
        "counterfactual",
        "can thiệp",
        "intervention",
    )
    EXPLICIT_COUNTERFACTUAL_PATTERNS = (
        r"\bdo\s*\(",
    )
    CONDITIONAL_TERMS = (
        "nếu",
        "giả sử",
        "trong trường hợp",
    )

    def __init__(
        self,
        store: CounterfactualResourceStore,
    ) -> None:
        self.store = store

    @staticmethod
    def _normalize(text: Any) -> str:
        value = safe_string(text).lower()
        return " ".join(value.split())

    @staticmethod
    def _contains_any(text: str, terms: Iterable[str]) -> bool:
        return any(term in text for term in terms)

    @staticmethod
    def _matches_any_pattern(
        text: str,
        patterns: Iterable[str],
    ) -> bool:
        return any(re.search(pattern, text) for pattern in patterns)

    def analyze_query(
        self,
        query: str,
    ) -> dict[str, Any]:
        normalized = self._normalize(query)

        has_direct = self._contains_any(normalized, self.DIRECT_TERMS)
        has_remove = (
            self._contains_any(normalized, self.REMOVE_TERMS)
            or self._matches_any_pattern(
                normalized,
                self.REMOVE_PATTERNS,
            )
        )
        has_disappears = self._contains_any(
            normalized,
            self.DISAPPEARS_TERMS,
        )
        # “không còn xảy ra” chứa substring “còn xảy ra”; tín hiệu phủ định
        # phải thắng để không đảo claim thành OUTCOME_REMAINS.
        has_remains = (
            not has_disappears
            and self._contains_any(normalized, self.REMAINS_TERMS)
        )
        has_necessary = (
            self._contains_any(
                normalized,
                self.NECESSITY_CLAIM_TERMS,
            )
            or self._matches_any_pattern(
                normalized,
                self.NECESSITY_CLAIM_PATTERNS,
            )
        )
        has_omittable = (
            self._contains_any(
                normalized,
                self.OMITTABLE_CLAIM_TERMS,
            )
            or self._matches_any_pattern(
                normalized,
                self.OMITTABLE_CLAIM_PATTERNS,
            )
        )
        has_explicit_counterfactual = (
            self._contains_any(
                normalized,
                self.EXPLICIT_COUNTERFACTUAL_TERMS,
            )
            or self._matches_any_pattern(
                normalized,
                self.EXPLICIT_COUNTERFACTUAL_PATTERNS,
            )
        )
        has_conditional = self._contains_any(
            normalized,
            self.CONDITIONAL_TERMS,
        )
        has_counterfactual = (
            has_remove or has_omittable or has_explicit_counterfactual
        )
        conditional_antecedent_only = (
            has_conditional and not has_counterfactual
        )

        # Explicit intervention có ưu tiên cao nhất. Một antecedent “Nếu A”
        # đơn thuần chỉ mô tả factual context và vẫn là STANDARD_CAUSAL.
        if has_remove and has_disappears:
            claim_type = "REMOVE_MEDIATOR_OUTCOME_DISAPPEARS"
        elif has_remove and has_remains:
            claim_type = "REMOVE_MEDIATOR_OUTCOME_REMAINS"
        elif has_omittable:
            claim_type = "MEDIATOR_OMITTABLE_CLAIM"
        elif has_necessary:
            claim_type = "MEDIATOR_NECESSARY_CLAIM"
        elif has_remove:
            claim_type = "COUNTERFACTUAL_UNSPECIFIED"
        elif has_direct:
            claim_type = "DIRECT_CAUSAL_CLAIM"
        elif has_explicit_counterfactual:
            claim_type = "COUNTERFACTUAL_UNSPECIFIED"
        else:
            claim_type = "STANDARD_CAUSAL"

        return {
            "normalized_query": normalized,
            "claim_type": claim_type,
            "intent_detection_version": self.INTENT_DETECTION_VERSION,
            "has_direct_indicator": has_direct,
            "has_remove_indicator": has_remove,
            "has_remains_indicator": has_remains,
            "has_disappears_indicator": has_disappears,
            "has_necessary_indicator": has_necessary,
            "has_omittable_indicator": has_omittable,
            "has_counterfactual_indicator": has_counterfactual,
            "has_explicit_counterfactual_indicator": (
                has_explicit_counterfactual
            ),
            "has_conditional_indicator": has_conditional,
            "conditional_antecedent_only": conditional_antecedent_only,
        }

    @staticmethod
    def _entity_tokens(value: str) -> list[str]:
        stopwords = {
            "cua", "của", "va", "và", "la", "là", "duoc", "được",
            "bi", "bị", "cho", "trong", "khi", "neu", "nếu", "thi", "thì",
            "mot", "một", "cac", "các", "co", "có", "khong", "không",
        }
        return [
            token
            for token in re.findall(r"[^\W_]+", value, flags=re.UNICODE)
            if len(token) >= 2 and token not in stopwords
        ]

    def _entity_alignment(
        self,
        *,
        normalized_query: str,
        entity_id: Any,
        entity_name: Any,
        minimum_token_coverage: float = 0.80,
    ) -> tuple[float, str]:
        normalized_id = self._normalize(entity_id)
        normalized_name = self._normalize(entity_name)

        if normalized_id:
            pattern = rf"(?<!\w){re.escape(normalized_id)}(?!\w)"
            if re.search(pattern, normalized_query):
                return 1.0, "exact_event_id"

        if (
            normalized_name
            and len(normalized_name) >= 4
            and normalized_name in normalized_query
        ):
            return 1.0, "exact_event_name"

        name_tokens = self._entity_tokens(normalized_name)
        if len(name_tokens) < 2:
            return 0.0, "no_match"
        query_tokens = set(self._entity_tokens(normalized_query))
        coverage = sum(token in query_tokens for token in name_tokens) / len(
            name_tokens
        )
        if coverage >= minimum_token_coverage:
            return coverage, "event_name_token_coverage"
        return 0.0, "no_match"

    def _ground_direct_endpoints(
        self,
        *,
        query: str,
        path_results: list[PathVerification],
        primary_path_ids: list[int],
    ) -> Optional[dict[str, Any]]:
        normalized_query = self._normalize(query)
        primary_set = set(primary_path_ids)
        ordered = sorted(
            path_results,
            key=lambda item: (
                item.original_path_id not in primary_set,
                item.original_path_id,
            ),
        )
        best: Optional[dict[str, Any]] = None

        for item in ordered:
            if (
                len(item.original_event_ids) < 2
                or len(item.original_event_nodes) < 2
                or len(item.original_event_names) < 2
            ):
                continue
            cause_confidence, cause_source = self._entity_alignment(
                normalized_query=normalized_query,
                entity_id=item.original_event_ids[0],
                entity_name=item.original_event_names[0],
            )
            effect_confidence, effect_source = self._entity_alignment(
                normalized_query=normalized_query,
                entity_id=item.original_event_ids[-1],
                entity_name=item.original_event_names[-1],
            )
            confidence = min(cause_confidence, effect_confidence)
            if confidence < 0.80:
                continue

            candidate = {
                "path_id": item.original_path_id,
                "cause_event_id": item.original_event_ids[0],
                "cause_event_name": item.original_event_names[0],
                "cause_event_node": item.original_event_nodes[0],
                "effect_event_id": item.original_event_ids[-1],
                "effect_event_name": item.original_event_names[-1],
                "effect_event_node": item.original_event_nodes[-1],
                "confidence": confidence,
                "source": (
                    ("primary_path" if item.original_path_id in primary_set else "candidate_path")
                    + f":{cause_source}+{effect_source}"
                ),
            }
            if item.original_path_id in primary_set:
                return candidate
            if best is None or candidate["confidence"] > best["confidence"]:
                best = candidate

        return best

    def _select_mediator_intervention(
        self,
        query: str,
        primary: PathVerification,
    ) -> tuple[Optional[dict[str, Any]], float, str]:
        interventions = primary.mediator_interventions or []
        if not interventions:
            return None, 0.0, "no_interventions"

        normalized_query = self._normalize(query)
        best_item: Optional[dict[str, Any]] = None
        best_confidence = 0.0
        best_source = "no_match"

        for item in interventions:
            confidence, source = self._entity_alignment(
                normalized_query=normalized_query,
                entity_id=item.get("mediator_event_id"),
                entity_name=item.get("mediator_event_name"),
            )
            if confidence > best_confidence:
                best_item = item
                best_confidence = confidence
                best_source = source

        if best_item is not None and best_confidence >= 0.80:
            return best_item, best_confidence, best_source
        return None, 0.0, "no_conservative_match"

    # ------------------------------------------------------------------
    # query_grounded (v2)
    # ------------------------------------------------------------------

    def _event_name(self, event_id: str) -> str:
        node = self.store.event_node_by_id.get(event_id) or f"EVENT::{event_id}"
        if self.store.graph.has_node(node):
            return event_name_from_node(self.store.graph, node)
        return event_id

    def _direct_rule_ids(self, cause_event_id: str, effect_event_id: str) -> list[str]:
        """Các quy tắc có điều kiện duy nhất là cause (TRUE) và hệ quả là effect."""

        scm = self.store.legal_scm
        if scm is None:
            return []
        return sorted(
            rule.rule_id
            for rule in scm.rules_by_effect.get(effect_event_id, ())
            if len(rule.conditions) == 1
            and rule.conditions[0].event_id == cause_event_id
            and rule.conditions[0].state is EventState.TRUE
        )

    def _decide_direct_rule(
        self,
        *,
        grounded: dict[str, Any],
        analysis: dict[str, Any],
        base_score: float,
    ) -> tuple[str, float, str, dict[str, Any]]:
        """Quan hệ "A trực tiếp dẫn đến C" xét ở mức quy tắc của LegalSCM.

        Ở v2 một CAUSES edge A→C có thể chỉ đến từ quy tắc nhiều điều kiện [A, B]→C; khi đó A
        không một mình dẫn đến C. Nhận định đúng khi có quy tắc mà điều kiện duy nhất là A.
        """

        if self.store.legal_scm is None:
            analysis.update({
                "grounded_direct_rule_ids": [],
                "grounded_direct_rule_exists": None,
            })
            return (
                "UNCERTAIN",
                UNRESOLVED_BASE_SCORE,
                "LegalSCM chưa được nạp nên không kiểm tra được quy tắc trực tiếp.",
                analysis,
            )
        rule_ids = self._direct_rule_ids(
            safe_string(grounded["cause_event_id"]),
            safe_string(grounded["effect_event_id"]),
        )
        analysis.update({
            "grounded_direct_rule_ids": rule_ids,
            "grounded_direct_rule_exists": bool(rule_ids),
        })
        if rule_ids:
            return (
                "SUPPORTED",
                max(0.65, base_score),
                "Có quy tắc mà điều kiện duy nhất là sự kiện nguyên nhân: "
                + ", ".join(rule_ids) + ".",
                analysis,
            )
        return (
            "REJECT_DIRECT_CLAIM",
            max(0.65, base_score),
            "Không có quy tắc nào chỉ cần riêng sự kiện nguyên nhân để tạo ra hệ quả; "
            "hệ quả chỉ được suy ra qua sự kiện trung gian hoặc cùng điều kiện khác.",
            analysis,
        )

    def _decide_query_grounded(
        self,
        *,
        primary: PathVerification,
        summary: dict[str, Any],
        analysis: dict[str, Any],
        base_score: float,
    ) -> tuple[str, float, str, dict[str, Any]]:
        """Chuyển kết quả của ``_verify_path_query_grounded`` thành quyết định của câu hỏi."""

        grounding = summary.get("grounding") or {}
        claim = summary.get("claim") or {}
        worlds = summary.get("worlds") or []
        interventions = sorted(summary.get("interventions") or {})
        conflicts = list(summary.get("world_conflicts") or [])
        fallback = bool(summary.get("fallback_used")) or not summary
        decision = safe_string(summary.get("decision")).upper()
        decided = not fallback and decision in {
            "SUPPORTED",
            "REJECT_DIRECT_CLAIM",
            "UNCERTAIN",
        }
        analysis.update({
            "path_verification_method": (
                QUERY_GROUNDED_ROUTE if decided else "topology_validation"
            ),
            "grounding_complete": bool(grounding.get("complete")),
            "grounding_reasons": list(grounding.get("reasons") or []),
            "claim_present": bool(claim.get("present")),
            "claim_anchored_on_primary_path": bool(claim.get("anchored_on_path")),
            "claim_anchor_level": safe_string(claim.get("anchor_level")),
            "claim_anchor_event_ids": list(claim.get("anchor_event_ids") or []),
            "world_count": len(worlds),
            "world_conflict_count": len(conflicts),
            "structural_conflict_count": len(conflicts),
            "structural_conflicting_event_ids": conflicts,
            "claim_value": safe_string(summary.get("claim_value")),
            "factual_claim_value": safe_string(summary.get("factual_claim_value")),
            "uncertain_from_unknown_facts": bool(
                decided and decision == "UNCERTAIN"
                and summary.get("uncertain_from_unknown_facts")
            ),
            "structural_intervention_requested": bool(interventions),
            "structural_intervention_executed": bool(
                summary.get("structural_intervention_executed")
            ),
            "structural_result_used": decided,
            "counterfactual_signal_source": (
                "legal_scm_world_state" if decided else ""
            ),
            "matched_mediator_id": "|".join(interventions),
            "matched_mediator_name": "; ".join(
                self._event_name(event_id) for event_id in interventions
            ),
            "factual_outcome": safe_string(summary.get("factual_outcome")),
            "counterfactual_outcome": (
                safe_string(summary.get("claim_value")) if interventions else ""
            ),
        })
        if not decided:
            reason = safe_string(summary.get("fallback_reason")) or (
                "đường chính không có kết quả query_grounded"
            )
            return (
                "UNCERTAIN",
                max(UNRESOLVED_BASE_SCORE, 0.5 * base_score),
                f"LegalSCM chưa kết luận được từ dữ kiện của câu hỏi: {reason}",
                analysis,
            )
        return (
            decision,
            clamp(primary.consistency_score),
            primary.explanation,
            analysis,
        )

    def verify(
        self,
        *,
        query: str,
        path_results: list[PathVerification],
        primary_path_ids: list[int],
        query_analysis: Optional[dict[str, Any]] = None,
    ) -> tuple[str, float, str, dict[str, Any]]:
        analysis = (
            dict(query_analysis)
            if isinstance(query_analysis, dict)
            else self.analyze_query(query)
        )
        claim_type = analysis["claim_type"]

        by_id = {
            item.original_path_id: item
            for item in path_results
        }
        primary = next(
            (
                by_id[path_id]
                for path_id in primary_path_ids
                if path_id in by_id
            ),
            None,
        )

        if primary is None:
            explanation = (
                "Không chọn được primary path hợp lệ để xác minh claim."
            )
            analysis.update({
                "primary_path_status": "MISSING",
                "matched_mediator_id": "",
                "matched_mediator_name": "",
                "mediator_alignment_confidence": 0.0,
                "mediator_alignment_source": "no_primary_path",
                "endpoint_alignment_confidence": 0.0,
                "endpoint_alignment_source": "no_primary_path",
            })
            return "UNCERTAIN", UNRESOLVED_BASE_SCORE, explanation, analysis

        primary_summary = (
            primary.counterfactual_summary
            if isinstance(primary.counterfactual_summary, dict)
            else {}
        )
        structural_summary = (
            primary_summary.get("engine") == "LegalSCM"
        )
        structural_fallback = bool(
            primary_summary.get("fallback_used")
        )
        path_verification_method = (
            StructuralCounterfactualVerifier.METHOD
            if structural_summary and not structural_fallback
            else "topology_validation"
        )
        path_rule_coverage = primary_summary.get("path_rule_coverage") or {}
        conflicts = list(
            primary_summary.get("factual_conflicting_event_ids") or []
        )
        analysis.update({
            "counterfactual_mode": safe_string(
                primary_summary.get("mode")
            ) or PATH_ABLATION_MODE,
            "path_verification_method": path_verification_method,
            "structural_fallback_used": structural_fallback,
            "structural_fallback_reason": safe_string(
                primary_summary.get("fallback_reason")
            ),
            "primary_path_status": primary.status,
            "primary_path_id": primary.original_path_id,
            "all_hops_covered": bool(
                path_rule_coverage.get("all_hops_covered")
            ),
            "structural_conflict_count": len(conflicts),
            "structural_conflicting_event_ids": conflicts,
            "factual_outcome": safe_string(
                primary_summary.get("factual_outcome")
            ),
            "structural_intervention_executed": bool(
                primary_summary.get("structural_intervention_executed")
            ),
        })

        base_score = clamp(
            max(primary.consistency_score, primary.original_path_score)
        )

        if claim_type == "DIRECT_CAUSAL_CLAIM":
            grounded = self._ground_direct_endpoints(
                query=query,
                path_results=path_results,
                primary_path_ids=primary_path_ids,
            )
            if grounded is None:
                analysis.update({
                    "grounded_cause_event_id": "",
                    "grounded_cause_event_name": "",
                    "grounded_cause_event_node": "",
                    "grounded_effect_event_id": "",
                    "grounded_effect_event_name": "",
                    "grounded_effect_event_node": "",
                    "endpoint_alignment_confidence": 0.0,
                    "endpoint_alignment_source": "no_conservative_match",
                })
                return (
                    "UNCERTAIN",
                    UNRESOLVED_BASE_SCORE,
                    "Không ground đủ chắc chắn cả cause và effect từ raw query.",
                    analysis,
                )

            start_node = safe_string(grounded["cause_event_node"])
            end_node = safe_string(grounded["effect_event_node"])
            direct_edge = bool(
                start_node
                and end_node
                and self.store.causal_event_graph.has_edge(
                    start_node,
                    end_node,
                )
            )
            analysis.update({
                "grounded_path_id": grounded["path_id"],
                "grounded_cause_event_id": grounded["cause_event_id"],
                "grounded_cause_event_name": grounded["cause_event_name"],
                "grounded_cause_event_node": start_node,
                "grounded_effect_event_id": grounded["effect_event_id"],
                "grounded_effect_event_name": grounded["effect_event_name"],
                "grounded_effect_event_node": end_node,
                "endpoint_alignment_confidence": grounded["confidence"],
                "endpoint_alignment_source": grounded["source"],
                "grounded_direct_edge_exists": direct_edge,
            })

            if (
                analysis.get("factual_context_mode")
                == FACTUAL_CONTEXT_QUERY_GROUNDED
            ):
                return self._decide_direct_rule(
                    grounded=grounded,
                    analysis=analysis,
                    base_score=base_score,
                )

            if direct_edge:
                return (
                    "SUPPORTED",
                    max(0.65, base_score),
                    "Grounded cause/effect có CAUSES edge trực tiếp trong graph.",
                    analysis,
                )

            return (
                "REJECT_DIRECT_CLAIM",
                max(0.65, base_score),
                "Grounded cause/effect không có CAUSES edge trực tiếp; graph chỉ hỗ trợ quan hệ gián tiếp hoặc không hỗ trợ.",
                analysis,
            )

        if (
            analysis.get("factual_context_mode")
            == FACTUAL_CONTEXT_QUERY_GROUNDED
        ):
            return self._decide_query_grounded(
                primary=primary,
                summary=primary_summary,
                analysis=analysis,
                base_score=base_score,
            )

        # Thiếu factual support không phải bằng chứng phủ định. Đặc biệt với
        # STANDARD_CAUSAL, UNRESOLVED/CONTRADICTED đều phải fallback UNCERTAIN.
        if claim_type == "STANDARD_CAUSAL":
            if primary.status == "SUPPORTED":
                explanation = (
                    "Primary path được factual validation và hỗ trợ quan hệ "
                    "nguyên nhân → hệ quả được hỏi."
                )
                return "SUPPORTED", max(0.55, base_score), explanation, analysis

            return (
                "UNCERTAIN",
                max(UNRESOLVED_BASE_SCORE, 0.5 * base_score),
                "Primary path chưa được factual validation đầy đủ; không suy diễn phủ định.",
                analysis,
            )

        if primary.status != "SUPPORTED":
            return (
                "UNCERTAIN",
                max(UNRESOLVED_BASE_SCORE, 0.5 * base_score),
                "Primary path chưa được xác minh đủ để đánh giá intervention claim.",
                analysis,
            )

        (
            intervention,
            mediator_alignment_confidence,
            mediator_alignment_source,
        ) = self._select_mediator_intervention(
            query,
            primary,
        )

        if intervention is None:
            analysis.update({
                "matched_mediator_id": "",
                "matched_mediator_name": "",
                "mediator_alignment_confidence": mediator_alignment_confidence,
                "mediator_alignment_source": mediator_alignment_source,
            })
            return (
                "UNCERTAIN",
                UNRESOLVED_BASE_SCORE,
                "Không ground được mediator trong query với confidence tối thiểu 0.80.",
                analysis,
            )

        intervention_status = safe_string(
            intervention.get("intervention_status")
        ).upper()
        alternative_paths = intervention.get("alternative_paths") or []
        verification_method = safe_string(
            intervention.get("verification_method")
        ) or "node_deletion_reachability"
        is_structural = (
            verification_method
            == StructuralCounterfactualVerifier.METHOD
        )
        structural_status = safe_string(
            intervention.get("structural_status")
        ).upper()
        factual_mediator_state = safe_string(
            intervention.get("factual_mediator_state")
        ).lower()
        factual_outcome = safe_string(
            intervention.get("factual_outcome")
        ).lower()
        counterfactual_outcome = safe_string(
            intervention.get("counterfactual_outcome")
        ).lower()

        # Với LegalSCM, topology chỉ là diagnostic. Tín hiệu quyết định là
        # trạng thái outcome trong thế giới được suy luận lại sau hard do().
        # Baseline cũ tiếp tục dùng sự tồn tại của alternative path.
        has_alternative = (
            counterfactual_outcome == EventState.TRUE.value
            if is_structural
            else bool(alternative_paths)
        )
        outcome_disappears = (
            counterfactual_outcome == EventState.FALSE.value
            if is_structural
            else (
                intervention_status == "NECESSARY"
                and not has_alternative
            )
        )

        analysis.update({
            "matched_mediator_id": safe_string(
                intervention.get("mediator_event_id")
            ),
            "matched_mediator_name": safe_string(
                intervention.get("mediator_event_name")
            ),
            "mediator_alignment_confidence": mediator_alignment_confidence,
            "mediator_alignment_source": mediator_alignment_source,
            "intervention_status": intervention_status,
            "verification_method": verification_method,
            "structural_result_used": is_structural,
            "structural_status": structural_status,
            "factual_mediator_state": factual_mediator_state,
            "factual_outcome": factual_outcome,
            "counterfactual_outcome": counterfactual_outcome,
            "outcome_changed": intervention.get("outcome_changed"),
            "counterfactual_outcome_remains": has_alternative,
            "counterfactual_signal_source": (
                "legal_scm_world_state"
                if is_structural
                else "node_deletion_reachability"
            ),
            # Các alternative path vẫn được báo cáo để làm ablation audit.
            "alternative_path_count": len(alternative_paths),
            "baseline_alternative_path_count": len(alternative_paths),
            "best_alternative_path_score": safe_float(
                intervention.get("best_alternative_path_score")
            ),
        })

        if claim_type in {
            "REMOVE_MEDIATOR_OUTCOME_REMAINS",
            "MEDIATOR_OMITTABLE_CLAIM",
        }:
            if has_alternative or intervention_status == "NON_NECESSARY":
                explanation = (
                    "LegalSCM suy luận outcome vẫn TRUE sau "
                    "do(mediator=FALSE); mediator không cần thiết trong "
                    "factual context này."
                    if is_structural
                    else (
                        "Sau khi xóa mediator khỏi graph vẫn tồn tại causal "
                        "path thay thế tới outcome."
                    )
                )
                return (
                    "SUPPORTED",
                    max(0.65, base_score),
                    explanation,
                    analysis,
                )
            if outcome_disappears or intervention_status == "NECESSARY":
                explanation = (
                    "LegalSCM suy luận outcome đổi TRUE→FALSE sau "
                    "do(mediator=FALSE); mediator là structurally necessary "
                    "trong factual context này."
                    if is_structural
                    else (
                        "Sau khi xóa mediator, outcome không còn reachable "
                        "trong giới hạn tìm kiếm."
                    )
                )
                return (
                    "REJECT_DIRECT_CLAIM",
                    max(0.65, base_score),
                    explanation,
                    analysis,
                )

        if claim_type in {
            "REMOVE_MEDIATOR_OUTCOME_DISAPPEARS",
            "MEDIATOR_NECESSARY_CLAIM",
        }:
            if outcome_disappears and intervention_status == "NECESSARY":
                explanation = (
                    "LegalSCM xác nhận do(mediator=FALSE) làm outcome đổi "
                    "TRUE→FALSE; mediator cần thiết trong factual context."
                    if is_structural
                    else (
                        "Node-deletion không tìm thấy đường thay thế; mediator "
                        "cần thiết theo reachability baseline."
                    )
                )
                return (
                    "SUPPORTED",
                    max(0.65, base_score),
                    explanation,
                    analysis,
                )
            if has_alternative or intervention_status == "NON_NECESSARY":
                explanation = (
                    "LegalSCM suy luận outcome vẫn TRUE sau "
                    "do(mediator=FALSE), nên mediator không phải điều kiện "
                    "cần thiết trong factual context."
                    if is_structural
                    else (
                        "Node-deletion tìm thấy đường thay thế nên mediator "
                        "không phải mắt xích bắt buộc."
                    )
                )
                return (
                    "REJECT_DIRECT_CLAIM",
                    max(0.65, base_score),
                    explanation,
                    analysis,
                )

        return (
            "UNCERTAIN",
            max(UNRESOLVED_BASE_SCORE, 0.5 * base_score),
            "Câu hỏi có yếu tố phản thực tế nhưng chưa đủ tín hiệu để kết luận nhị phân.",
            analysis,
        )


def promote_primary_path_evidence(
    *,
    verified: list[EvidenceVerification],
    uncertain: list[EvidenceVerification],
    removed: list[EvidenceVerification],
    primary_path_ids: list[int],
    verified_top_k: int,
) -> tuple[
    list[EvidenceVerification],
    list[EvidenceVerification],
    list[EvidenceVerification],
]:
    """Ưu tiên KEEP các rule thuộc primary path sau khi xác minh cấu trúc."""

    primary_set = set(primary_path_ids)
    if not primary_set:
        return verified, uncertain, removed

    all_items = verified + uncertain + removed
    new_verified: list[EvidenceVerification] = []
    new_uncertain: list[EvidenceVerification] = []
    new_removed: list[EvidenceVerification] = []

    for item in all_items:
        primary_supported = bool(
            set(item.verified_path_ids) & primary_set
        )

        if primary_supported and not item.rejected_path_ids:
            item.verification_score = clamp(
                item.verification_score
                + PRIMARY_PATH_EVIDENCE_BONUS
            )
            item.decision = "KEEP"
            item.reasons.append(
                "Evidence thuộc primary path đã thực sự SUPPORTED."
            )
            new_verified.append(item)
        elif item.decision == "KEEP":
            new_verified.append(item)
        elif item.decision == "REMOVE":
            new_removed.append(item)
        else:
            new_uncertain.append(item)

    def sort_key(item: EvidenceVerification) -> tuple[float, float, int]:
        belongs = bool(
            set(item.verified_path_ids) & primary_set
        )
        return (
            float(belongs),
            item.verification_score,
            -item.original_rank,
        )

    new_verified.sort(key=sort_key, reverse=True)
    new_uncertain.sort(
        key=lambda item: item.verification_score,
        reverse=True,
    )
    new_removed.sort(
        key=lambda item: item.verification_score,
    )

    return (
        new_verified[:verified_top_k],
        new_uncertain,
        new_removed,
    )


# ============================================================
# END-TO-END PIPELINE
# ============================================================

class CounterfactualVerificationPipeline:
    def __init__(self, store: CounterfactualResourceStore) -> None:
        self.store = store
        self.searcher = NodeDeletionPathSearcher(store)
        self.path_verifier = CounterfactualPathVerifier(
            store=store,
            searcher=self.searcher,
        )
        self.structural_verifier = StructuralCounterfactualVerifier(
            store=store,
            baseline_verifier=self.path_verifier,
        )
        self.evidence_verifier = EvidenceVerifier(store)
        self.primary_path_selector = PrimaryPathSelector(store)
        self.claim_verifier = QueryAwareClaimVerifier(store)

    def run(
        self,
        *,
        counterfactual_mode: str = DEFAULT_COUNTERFACTUAL_MODE,
        max_cf_hops: int = DEFAULT_MAX_CF_HOPS,
        max_cf_paths: int = DEFAULT_MAX_CF_PATHS,
        verified_top_k: int = DEFAULT_VERIFIED_TOP_K,
        keep_threshold: float = DEFAULT_KEEP_THRESHOLD,
        reject_threshold: float = DEFAULT_REJECT_THRESHOLD,
        cf_top_k: int = 5,
        mapping_top_k: int = 5,
        mapping_threshold: float = 0.42,
        allow_primary_path_switch: bool = False,
        primary_path_switch_margin: float = 0.05,
        structural_primary_path_only: bool = True,
        factual_context_mode: str = DEFAULT_FACTUAL_CONTEXT_MODE,
        **_: Any,
    ) -> VerificationResult:
        require_implemented_factual_context(factual_context_mode)
        valid_modes = {STRUCTURAL_SCM_MODE, PATH_ABLATION_MODE}
        if counterfactual_mode not in valid_modes:
            choices = ", ".join(sorted(valid_modes))
            raise ValueError(
                f"counterfactual_mode phải thuộc {{{choices}}}, "
                f"nhận được: {counterfactual_mode!r}."
            )
        query_grounded = factual_context_mode == FACTUAL_CONTEXT_QUERY_GROUNDED
        if query_grounded and counterfactual_mode != STRUCTURAL_SCM_MODE:
            raise ValueError(
                "factual_context_mode=query_grounded chỉ dùng với "
                f"counterfactual_mode={STRUCTURAL_SCM_MODE}."
            )

        # Route được quyết định duy nhất từ raw query runtime. Không đọc
        # question_type, gold label hay requires_counterfactual.
        query = safe_string(
            self.store.retrieval_result.get("query")
        )
        route_analysis = self.claim_verifier.analyze_query(query)
        claim_type = safe_string(route_analysis.get("claim_type"))
        intervention_claim_types = {
            "REMOVE_MEDIATOR_OUTCOME_DISAPPEARS",
            "REMOVE_MEDIATOR_OUTCOME_REMAINS",
            "MEDIATOR_NECESSARY_CLAIM",
            "MEDIATOR_OMITTABLE_CLAIM",
            "COUNTERFACTUAL_UNSPECIFIED",
        }
        # query_grounded đánh giá giả định "không có X" bằng do() trong các thế
        # giới dựng từ câu hỏi, nên không chạy node-deletion search.
        run_interventions = (
            claim_type in intervention_claim_types and not query_grounded
        )

        if claim_type == "DIRECT_CAUSAL_CLAIM" and query_grounded:
            verification_route = GROUNDED_DIRECT_RULE_ROUTE
            verification_method = GROUNDED_DIRECT_RULE_ROUTE
        elif claim_type == "DIRECT_CAUSAL_CLAIM":
            verification_route = "grounded_direct_edge_topology"
            verification_method = "grounded_direct_edge_topology"
        elif query_grounded:
            verification_route = QUERY_GROUNDED_ROUTE
            verification_method = QUERY_GROUNDED_ROUTE
        elif claim_type == "STANDARD_CAUSAL":
            verification_route = "legal_scm_factual_validation"
            verification_method = (
                "legal_scm_factual_validation"
                if counterfactual_mode == STRUCTURAL_SCM_MODE
                else "topology_validation"
            )
        else:
            verification_route = "legal_scm_factual_do_intervention"
            verification_method = (
                StructuralCounterfactualVerifier.METHOD
                if counterfactual_mode == STRUCTURAL_SCM_MODE
                else "node_deletion_reachability"
            )

        route_analysis.update({
            "verification_route": verification_route,
            "structural_factual_validation_requested": bool(
                counterfactual_mode == STRUCTURAL_SCM_MODE
                and claim_type != "DIRECT_CAUSAL_CLAIM"
            ),
            "structural_intervention_requested": bool(
                counterfactual_mode == STRUCTURAL_SCM_MODE
                and run_interventions
            ),
            "structural_primary_path_only": bool(
                structural_primary_path_only
            ),
        })
        # Chỉ thêm khóa khi khác seed_only để output v1 không đổi.
        if query_grounded:
            route_analysis["factual_context_mode"] = factual_context_mode
            route_analysis["query_grounding_version"] = QUERY_GROUNDING_VERSION

        original_paths = self.store.retrieval_result.get("causal_paths", [])
        path_results: list[PathVerification] = []
        print(
            f"\nVerifying {len(original_paths)} causal paths "
            f"via {verification_route}..."
        )

        for path_id, path in enumerate(original_paths):
            if not isinstance(path, dict):
                verification = self.path_verifier._unresolved(
                    path_id=path_id,
                    explanation="Causal path không phải JSON object.",
                )
            else:
                use_structural = bool(
                    counterfactual_mode == STRUCTURAL_SCM_MODE
                    and claim_type != "DIRECT_CAUSAL_CLAIM"
                    and (
                        path_id == 0
                        or not structural_primary_path_only
                    )
                )
                if use_structural:
                    verification = self.structural_verifier.verify_path(
                        path_id=path_id,
                        original_path=path,
                        max_hops=max_cf_hops,
                        max_paths=max_cf_paths,
                        run_interventions=run_interventions,
                        factual_context_mode=factual_context_mode,
                    )
                else:
                    baseline_interventions = bool(
                        counterfactual_mode == PATH_ABLATION_MODE
                        and run_interventions
                    )
                    verification = self.path_verifier.verify_path(
                        path_id=path_id,
                        original_path=path,
                        max_hops=max_cf_hops,
                        max_paths=max_cf_paths,
                        run_interventions=baseline_interventions,
                    )
            path_results.append(verification)
            print(
                f"- Path {path_id}: {verification.status} "
                f"score={verification.consistency_score:.4f}"
            )

        primary_path_ids = self.primary_path_selector.select(
            path_results,
            target_hops=safe_int(
                self.store.retrieval_result
                .get("configuration", {})
                .get("max_hops"),
                DEFAULT_TARGET_HOPS,
            ),
            top_k=1,
            allow_path_switch=allow_primary_path_switch,
            switch_margin=primary_path_switch_margin,
            preferred_path_id=0,
        )

        verified, uncertain, removed = self.evidence_verifier.verify_all(
            path_verifications=path_results,
            keep_threshold=keep_threshold,
            reject_threshold=reject_threshold,
            verified_top_k=max(verified_top_k, 1),
        )

        verified, uncertain, removed = promote_primary_path_evidence(
            verified=verified,
            uncertain=uncertain,
            removed=removed,
            primary_path_ids=primary_path_ids,
            verified_top_k=verified_top_k,
        )

        (
            final_decision,
            decision_score,
            decision_explanation,
            query_analysis,
        ) = self.claim_verifier.verify(
            query=query,
            path_results=path_results,
            primary_path_ids=primary_path_ids,
            query_analysis=route_analysis,
        )

        status_counts = {
            status: sum(item.status == status for item in path_results)
            for status in ("SUPPORTED", "CONTRADICTED", "UNRESOLVED")
        }
        structural_summaries = [
            item.counterfactual_summary
            for item in path_results
            if (
                isinstance(item.counterfactual_summary, dict)
                and item.counterfactual_summary.get("engine") == "LegalSCM"
            )
        ]
        structural_paths = sum(
            not bool(summary.get("fallback_used"))
            for summary in structural_summaries
        )
        structural_fallback_paths = sum(
            bool(summary.get("fallback_used"))
            for summary in structural_summaries
        )
        structural_intervention_paths = sum(
            bool(summary.get("structural_intervention_executed"))
            for summary in structural_summaries
        )
        structural_intervention_executed = bool(
            structural_intervention_paths
        )
        query_analysis["structural_intervention_executed"] = (
            structural_intervention_executed
        )

        primary_results = [
            item
            for item in path_results
            if item.original_path_id in set(primary_path_ids)
        ]
        consistency = (
            sum(item.consistency_score for item in primary_results)
            / len(primary_results)
            if primary_results
            else (
                sum(item.consistency_score for item in path_results)
                / len(path_results)
                if path_results
                else 0.0
            )
        )

        # Confidence bám theo quyết định claim và primary path, không còn bị
        # làm loãng bởi hàng chục path phụ.
        confidence = clamp(
            0.65 * decision_score
            + 0.35 * consistency
        )

        print(
            "Primary path IDs:",
            primary_path_ids,
        )
        print(
            "Final decision:",
            final_decision,
            f"score={decision_score:.4f}",
        )

        rule_encoding_summary = (
            self.store.legal_scm.to_sparse_rule_encoding().summary()
            if self.store.legal_scm is not None
            else {}
        )

        return VerificationResult(
            query=query,
            configuration={
                "cf_top_k": cf_top_k,
                "mapping_top_k": mapping_top_k,
                "mapping_threshold": mapping_threshold,
                "verification_route": verification_route,
                "structural_intervention_executed": structural_intervention_executed,
                "structural_primary_path_only": bool(structural_primary_path_only),
                "allow_primary_path_switch": bool(allow_primary_path_switch),
                "primary_path_switch_margin": primary_path_switch_margin,
                "max_cf_hops": max_cf_hops,
                "max_cf_paths": max_cf_paths,
                "verified_top_k": verified_top_k,
                "keep_threshold": keep_threshold,
                "reject_threshold": reject_threshold,
                "alternative_path_threshold": DEFAULT_ALTERNATIVE_PATH_THRESHOLD,
                "counterfactual_mode": counterfactual_mode,
                "verification_method": verification_method,
                "rules_path": (
                    str(self.store.rules_path)
                    if self.store.rules_path is not None
                    else ""
                ),
                "legal_scm_loaded": self.store.legal_scm is not None,
                "rule_semantics": rule_encoding_summary,
                "scm_load_error": self.store.scm_load_error,
                "step4_version": STEP4_VERSION,
                "semantic_mapping_enabled": False,
                "model_name": self.store.model_name,
                **(
                    {
                        "factual_context_mode": factual_context_mode,
                        "query_grounding_version": QUERY_GROUNDING_VERSION,
                    }
                    if query_grounded
                    else {}
                ),
            },
            statistics={
                # Giữ cả tên trường cũ và mới để tương thích với Step 5/5.5.
                "original_paths": len(path_results),
                "total_paths": len(path_results),
                "path_status_counts": status_counts,
                "status_counts": status_counts,
                "counterfactual_mode": counterfactual_mode,
                "verification_route": verification_route,
                "structural_intervention_executed": structural_intervention_executed,
                "structural_intervention_paths": structural_intervention_paths,
                "structural_paths": structural_paths,
                "structural_fallback_paths": structural_fallback_paths,
                "path_ablation_paths": (
                    len(path_results)
                    if counterfactual_mode == PATH_ABLATION_MODE
                    else 0
                ),
                "legal_scm_loaded": self.store.legal_scm is not None,
                "original_evidence": len(self.store.retrieval_result.get("evidence", [])),
                "total_evidence": len(self.store.retrieval_result.get("evidence", [])),
                "verified_evidence": len(verified),
                "uncertain_evidence": len(uncertain),
                "removed_evidence": len(removed),
                "primary_path_ids": primary_path_ids,
                "final_decision": final_decision,
                "decision_score": decision_score,
            },
            path_verifications=[asdict(item) for item in path_results],
            verified_evidence=[asdict(item) for item in verified],
            uncertain_evidence=[asdict(item) for item in uncertain],
            removed_evidence=[asdict(item) for item in removed],
            consistency_score=consistency,
            confidence=confidence,
            final_decision=final_decision,
            decision_score=decision_score,
            decision_explanation=decision_explanation,
            primary_path_ids=primary_path_ids,
            query_analysis=query_analysis,
            verification_method=verification_method,
        )


def run_counterfactual_verification(
    *,
    graph_path: str = GRAPH_PATH,
    memory_path: str = MEMORY_PATH,
    rules_path: Optional[str] = RULES_PATH,
    retrieval_result_path: str = RETRIEVAL_RESULT_PATH,
    output_path: str = OUTPUT_PATH,
    counterfactual_mode: str = DEFAULT_COUNTERFACTUAL_MODE,
    embeddings_path: Optional[str] = None,
    counterfactual_map_path: Optional[str] = None,
    model_name: Optional[str] = None,
    enable_semantic_mapping: bool = False,
    max_cf_hops: int = DEFAULT_MAX_CF_HOPS,
    max_cf_paths: int = DEFAULT_MAX_CF_PATHS,
    verified_top_k: int = DEFAULT_VERIFIED_TOP_K,
    keep_threshold: float = DEFAULT_KEEP_THRESHOLD,
    reject_threshold: float = DEFAULT_REJECT_THRESHOLD,
    **kwargs: Any,
) -> dict[str, Any]:
    store = CounterfactualResourceStore(
        graph_path=graph_path,
        memory_path=memory_path,
        retrieval_result_path=retrieval_result_path,
        rules_path=rules_path,
        embeddings_path=embeddings_path,
        counterfactual_map_path=counterfactual_map_path,
        model_name=model_name,
        enable_semantic_mapping=enable_semantic_mapping,
    )
    result = CounterfactualVerificationPipeline(store).run(
        counterfactual_mode=counterfactual_mode,
        max_cf_hops=max_cf_hops,
        max_cf_paths=max_cf_paths,
        verified_top_k=verified_top_k,
        keep_threshold=keep_threshold,
        reject_threshold=reject_threshold,
        **kwargs,
    )
    payload = json_serializable(asdict(result))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    return payload


def save_result(result: VerificationResult | dict[str, Any], output_path: str) -> None:
    payload = asdict(result) if isinstance(result, VerificationResult) else result
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_serializable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved verification result: {path}")


def print_summary(result: VerificationResult | dict[str, Any]) -> None:
    payload = asdict(result) if isinstance(result, VerificationResult) else result
    stats = payload.get("statistics", {})
    print("\n" + "=" * 80)
    print("COUNTERFACTUAL VERIFICATION - MEDIATOR INTERVENTION")
    print("=" * 80)
    print("Query:", payload.get("query", ""))
    print("Step 4 version:", payload.get("configuration", {}).get("step4_version", ""))
    print("Path status:", stats.get("status_counts", {}))
    print("Primary path IDs:", payload.get("primary_path_ids", []))
    print("Final decision:", payload.get("final_decision", "UNCERTAIN"))
    print("Decision score:", f"{safe_float(payload.get('decision_score')):.4f}")
    print("Decision explanation:", payload.get("decision_explanation", ""))
    print("Consistency:", f"{safe_float(payload.get('consistency_score')):.4f}")
    print("Confidence:", f"{safe_float(payload.get('confidence')):.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Counterfactual verification bằng LegalSCM do-intervention "
            "hoặc node-deletion ablation."
        )
    )
    parser.add_argument("--graph", default=GRAPH_PATH)
    parser.add_argument("--memory", default=MEMORY_PATH)
    parser.add_argument("--rules", default=RULES_PATH)
    parser.add_argument("--retrieval-result", default=RETRIEVAL_RESULT_PATH)
    parser.add_argument("--output", default=OUTPUT_PATH)
    parser.add_argument(
        "--counterfactual-mode",
        choices=(STRUCTURAL_SCM_MODE, PATH_ABLATION_MODE),
        default=DEFAULT_COUNTERFACTUAL_MODE,
    )
    parser.add_argument("--max-cf-hops", type=int, default=DEFAULT_MAX_CF_HOPS)
    parser.add_argument("--max-cf-paths", type=int, default=DEFAULT_MAX_CF_PATHS)
    parser.add_argument("--verified-top-k", type=int, default=DEFAULT_VERIFIED_TOP_K)
    parser.add_argument("--keep-threshold", type=float, default=DEFAULT_KEEP_THRESHOLD)
    parser.add_argument("--reject-threshold", type=float, default=DEFAULT_REJECT_THRESHOLD)
    parser.add_argument(
        "--allow-primary-path-switch",
        action="store_true",
        help="Cho phép Step 4 thay Step-3 path 0 khi candidate tốt hơn đủ margin.",
    )
    parser.add_argument(
        "--primary-path-switch-margin",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--factual-context-mode",
        choices=FACTUAL_CONTEXT_MODES,
        default=DEFAULT_FACTUAL_CONTEXT_MODE,
        help=(
            "seed_only (v1): ngữ cảnh thực tế chỉ gồm sự kiện đầu của path. "
            "query_grounded (v2): dựng ngữ cảnh từ dữ kiện của câu hỏi và đánh "
            "giá nhận định trong các thế giới đó; cần structural_scm."
        ),
    )
    # Tham số cũ được giữ để script gọi ngoài không bị vỡ.
    parser.add_argument("--embeddings", default=None)
    parser.add_argument("--counterfactual-map", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--disable-semantic-mapping", action="store_true")
    parser.add_argument("--cf-top-k", type=int, default=5)
    parser.add_argument("--mapping-top-k", type=int, default=5)
    parser.add_argument("--mapping-threshold", type=float, default=0.42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_cf_hops < 1 or args.max_cf_paths < 1:
        raise ValueError("max-cf-hops và max-cf-paths phải lớn hơn 0.")
    if not 0.0 <= args.reject_threshold <= args.keep_threshold <= 1.0:
        raise ValueError("Cần thỏa mãn 0 <= reject-threshold <= keep-threshold <= 1.")
    if not 0.0 <= args.primary_path_switch_margin <= 1.0:
        raise ValueError("primary-path-switch-margin phải thuộc [0, 1].")

    payload = run_counterfactual_verification(
        graph_path=args.graph,
        memory_path=args.memory,
        rules_path=args.rules,
        retrieval_result_path=args.retrieval_result,
        output_path=args.output,
        counterfactual_mode=args.counterfactual_mode,
        max_cf_hops=args.max_cf_hops,
        max_cf_paths=args.max_cf_paths,
        verified_top_k=args.verified_top_k,
        keep_threshold=args.keep_threshold,
        reject_threshold=args.reject_threshold,
        allow_primary_path_switch=args.allow_primary_path_switch,
        primary_path_switch_margin=args.primary_path_switch_margin,
        factual_context_mode=args.factual_context_mode,
        cf_top_k=args.cf_top_k,
        mapping_top_k=args.mapping_top_k,
        mapping_threshold=args.mapping_threshold,
    )
    print_summary(payload)


if __name__ == "__main__":
    main()
