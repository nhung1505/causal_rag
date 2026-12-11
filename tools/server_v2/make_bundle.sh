#!/usr/bin/env bash
# Tạo gói mã + dữ liệu v2 từ commit hiện tại để tải lên máy chủ (dùng khi máy chủ không git pull được).
# Chạy trên máy cục bộ: bash tools/server_v2/make_bundle.sh  ->  dist/causal_rag_v2_server_<commit>.tar.gz
# Trên máy chủ: tar -xzf causal_rag_v2_server_<commit>.tar.gz  ->  thư mục causal_rag_v2/
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PATHS=(
  2_build_causal_memory.py
  3_multi_hop_causal_retriever.py
  4_counterfactual_verification.py
  7_compute_evaluation_metrics.py
  9_generate_vanilla_rag_predictions.py
  10_generate_system_baselines.py
  11_compare_system_baselines.py
  causal_core
  tools/experiments_v2
  tools/server_v2
  data/v2
  data_versions/v2_sha256.txt
)

if ! git diff --quiet HEAD -- "${PATHS[@]}" || [ -n "$(git ls-files --others --exclude-standard -- "${PATHS[@]}")" ]; then
  echo "Có thay đổi chưa commit trong các file của gói. Commit trước để gói khớp một commit." >&2
  git status --short -- "${PATHS[@]}" >&2
  exit 1
fi

rev="$(git rev-parse --short HEAD)"
mkdir -p dist
out="dist/causal_rag_v2_server_${rev}.tar.gz"
git archive --format=tar.gz --prefix=causal_rag_v2/ -o "$out" HEAD "${PATHS[@]}"
echo "Đã tạo $out ($(du -h "$out" | cut -f1)) từ commit $rev"
echo "sha256: $(shasum -a 256 "$out" | cut -d' ' -f1)"
