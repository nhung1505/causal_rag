#!/usr/bin/env bash
# Pipeline v2 trên máy chủ: Bước 2 (BGE-M3) -> chọn cấu hình Bước 3 trên dev -> Bước 10 trên test -> Bước 11.
#
#   bash tools/server_v2/run_v2.sh check                    # môi trường, dữ liệu, Ollama
#   SMOKE=1 bash tools/server_v2/run_v2.sh all              # chạy thử 3 câu mỗi lần chạy, kết quả ở thư mục *_smoke
#   nohup bash tools/server_v2/run_v2.sh all >/dev/null 2>&1 &
#   tail -f logs/run_v2_*.log                               # theo dõi
#   bash tools/server_v2/run_v2.sh results                  # gói kết quả để mang về máy
#
# Bước: check | memory | tune | test | compare | results | all (= tất cả theo thứ tự trên).
# Chạy lại cùng lệnh sẽ tiếp tục từ chỗ dừng: phần đã xong được bỏ qua, Bước 10 chạy với --resume.
#
# Biến môi trường (đều có mặc định):
#   PY           lệnh Python có faiss, sentence-transformers (mặc định: python)
#   OLLAMA_URL   mặc định http://localhost:11434;  MODEL  mặc định qwen3:8b
#   BATCH        batch size của BGE-M3 ở Bước 2 (mặc định 16; GPU nhiều bộ nhớ có thể dùng 64)
#   MAX_HOPS, CONJ (on|off)  dùng cấu hình Bước 3 này và bỏ qua bước tune
#   LIMIT        chỉ chạy N câu đầu (0 = tất cả); SMOKE=1 đặt LIMIT=3 và ghi vào thư mục riêng
#   FORCE_MEMORY=1  dựng lại bộ nhớ Bước 2 dù đã có
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

read -r -a PYCMD <<< "${PY:-python}"
OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
MODEL="${MODEL:-qwen3:8b}"
EMBED_MODEL="${EMBED_MODEL:-BAAI/bge-m3}"
BATCH="${BATCH:-16}"
if [ "${SMOKE:-0}" = "1" ]; then
  LIMIT="${LIMIT:-3}"
  SUFFIX="_smoke"
else
  LIMIT="${LIMIT:-0}"
  SUFFIX=""
fi

V2=data/v2
MEM_DIR="${MEM_DIR:-$V2}"
RUN_DIR="${RUN_DIR:-data/baselines/system_level_v2$SUFFIX}"
TUNE_DIR="${TUNE_DIR:-data_quality/step3_tuning_dev$SUFFIX}"
CMP_DIR="${CMP_DIR:-evaluation_results/system_level_comparison_benchmark_v2_test$SUFFIX}"
DIST_DIR="${DIST_DIR:-dist}"
LOG_DIR="${LOG_DIR:-logs}"

MEMORY="$MEM_DIR/causal_memory_v2.csv"
INDEX="$MEM_DIR/causal_memory_v2.index"
EMB="$MEM_DIR/causal_memory_v2_embeddings.npy"
ARTICLE_INDEX="$MEM_DIR/vanilla_rag_articles_v2.index"
ARTICLE_META="$MEM_DIR/vanilla_rag_articles_v2_meta.json"
BENCH_DEV="$V2/benchmark/blhs_benchmark_v2_dev.json"
BENCH_TEST="$V2/benchmark/blhs_benchmark_v2_test.json"
GRAPH="$V2/legal_causal_knowledge_graph_v2.graphml"
RULES="$V2/blhs_rules_v2.json"
RUN_NAMES=(llm_only llm_only_no_abstain vanilla_rag causal_path_rag full_legal_scm full_legal_scm_seed)

LIMIT_ARGS=()
if [ "$LIMIT" != "0" ]; then
  LIMIT_ARGS=(--limit "$LIMIT")
fi

mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/run_v2${SUFFIX}_${1:-all}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

py() { "${PYCMD[@]}" "$@"; }
log() { printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"; }
field() { py tools/server_v2/json_field.py "$1" "$2"; }

require_memory() {
  if [ ! -f "$MEMORY" ] || [ ! -f "$INDEX" ] || [ ! -f "$EMB" ]; then
    echo "Chưa có bộ nhớ Bước 2 ($MEMORY). Chạy bước memory trước." >&2
    exit 1
  fi
}

stage_check() {
  log "Kiểm tra môi trường"
  local extra=()
  if [ "${1:-}" = "require-ollama" ]; then
    extra=(--require-ollama)
  fi
  py tools/server_v2/check_env.py --ollama-url "$OLLAMA_URL" --model "$MODEL" \
    --embedding-model "$EMBED_MODEL" ${extra[@]+"${extra[@]}"}
}

stage_memory() {
  if [ -f "$MEMORY" ] && [ -f "$INDEX" ] && [ -f "$EMB" ] && [ "${FORCE_MEMORY:-0}" != "1" ]; then
    log "Bước 2: đã có bộ nhớ ở $MEM_DIR, bỏ qua (FORCE_MEMORY=1 để dựng lại)"
    return 0
  fi
  log "Bước 2: dựng bộ nhớ v2 bằng $EMBED_MODEL, batch $BATCH (GPU: vài phút; CPU: có thể hơn 1 giờ)"
  local tmp="$MEM_DIR/.tmp_step2"
  rm -rf "$tmp"
  mkdir -p "$tmp"
  py 2_build_causal_memory.py \
    --input "$V2/blhs_rules_v2_flat.json" --graph "$GRAPH" \
    --memory-output "$tmp/causal_memory_v2.csv" \
    --index-output "$tmp/causal_memory_v2.index" \
    --embeddings-output "$tmp/causal_memory_v2_embeddings.npy" \
    --model "$EMBED_MODEL" --batch-size "$BATCH"
  # Chỉ chuyển sang chỗ chính khi Bước 2 chạy xong, để lần chạy bị ngắt không để lại file dở.
  mv "$tmp/causal_memory_v2.csv" "$MEMORY"
  mv "$tmp/causal_memory_v2.index" "$INDEX"
  mv "$tmp/causal_memory_v2_embeddings.npy" "$EMB"
  rmdir "$tmp"
}

stage_tune() {
  if [ -n "${MAX_HOPS:-}" ] && [ -n "${CONJ:-}" ]; then
    log "Bước 3: dùng MAX_HOPS=$MAX_HOPS CONJ=$CONJ, bỏ qua tune"
    return 0
  fi
  require_memory
  mkdir -p "$TUNE_DIR"
  local hops conj out
  for hops in 2 3; do
    for conj in on off; do
      out="$TUNE_DIR/h${hops}_${conj}.json"
      if [ -f "$out" ]; then
        log "tune max_hops=$hops conjunction=$conj: đã có, bỏ qua"
        continue
      fi
      log "tune max_hops=$hops conjunction=$conj trên dev (Bước 3 + Bước 4 + cổng commit, không gọi LLM)"
      py tools/experiments_v2/check_step10_v2_prepare.py --resources real --benchmark "$BENCH_DEV" \
        --memory "$MEMORY" --causal-index "$INDEX" --embeddings "$EMB" \
        --max-hops "$hops" --conjunction "$conj" --limit "$LIMIT" --output "$out.tmp"
      mv "$out.tmp" "$out"
    done
  done
  log "Chọn cấu hình Bước 3"
  py tools/server_v2/select_step3_config.py --dir "$TUNE_DIR"
}

resolve_config() {
  if [ -n "${MAX_HOPS:-}" ] && [ -n "${CONJ:-}" ]; then
    HOPS="$MAX_HOPS"
    CONJUNCTION="$CONJ"
    return 0
  fi
  if [ ! -f "$TUNE_DIR/choice.json" ]; then
    echo "Thiếu $TUNE_DIR/choice.json: chạy bước tune hoặc đặt MAX_HOPS và CONJ." >&2
    exit 1
  fi
  HOPS="$(field "$TUNE_DIR/choice.json" max_hops)"
  CONJUNCTION="$(field "$TUNE_DIR/choice.json" conjunction)"
}

run10() {
  local name="$1" mode="$2"
  shift 2
  local dir="$RUN_DIR/test/$name"
  if [ -f "$dir/run_log.json" ] && [ "$(field "$dir/run_log.json" status)" = "COMPLETED" ]; then
    log "Bước 10 $name: đã xong, bỏ qua"
    return 0
  fi
  log "Bước 10 $name (mode $mode) trên test"
  mkdir -p "$dir"
  py 10_generate_system_baselines.py --mode "$mode" --model "$MODEL" --ollama-url "$OLLAMA_URL" \
    --benchmark "$BENCH_TEST" \
    --output "$dir/predictions.json" --jsonl-output "$dir/predictions.jsonl" \
    --errors-output "$dir/errors.json" --run-log "$dir/run_log.json" --work-dir "$dir/intermediate" \
    --resume --retry-errors ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"} "$@"
}

stage_test() {
  require_memory
  resolve_config
  local conj_flag=()
  if [ "$CONJUNCTION" = "on" ]; then
    conj_flag=(--conjunction-aware-retrieval)
  fi
  local causal=(--graph "$GRAPH" --memory "$MEMORY" --causal-index "$INDEX" --embeddings "$EMB"
                --rules "$RULES" --max-hops "$HOPS" ${conj_flag[@]+"${conj_flag[@]}"})
  log "Cấu hình Bước 3 cho test: max_hops=$HOPS, conjunction=$CONJUNCTION"
  run10 llm_only llm_only
  run10 llm_only_no_abstain llm_only --llm-decision-policy no_abstention
  run10 vanilla_rag vanilla_rag --corpus "$V2/raw_articles_v2.json" \
    --article-index "$ARTICLE_INDEX" --article-index-meta "$ARTICLE_META"
  run10 causal_path_rag causal_path_rag "${causal[@]}"
  run10 full_legal_scm full_legal_scm "${causal[@]}" --scm-factual-context query_grounded
  # Đối chứng: Bước 4 kiểu v1 (seed_only) trên cùng dữ liệu v2.
  run10 full_legal_scm_seed full_legal_scm "${causal[@]}"
}

stage_compare() {
  local predictions=() name
  for name in "${RUN_NAMES[@]}"; do
    if [ -f "$RUN_DIR/test/$name/predictions.json" ]; then
      predictions+=("$name=$RUN_DIR/test/$name/predictions.json")
    else
      log "Bước 11: thiếu $name, bỏ khỏi so sánh"
    fi
  done
  log "Bước 11: so sánh ${#predictions[@]} lần chạy trên test"
  # llm_only_no_abstain khác chính sách quyết định; như lần chạy v1, chênh lệch này được ghi vào báo cáo.
  py 11_compare_system_baselines.py --benchmark "$BENCH_TEST" --output-dir "$CMP_DIR" \
    --reference full_legal_scm --allow-contract-mismatch --predictions "${predictions[@]}"
}

stage_results() {
  mkdir -p "$DIST_DIR"
  local out="$DIST_DIR/v2_results${SUFFIX}_$(date +%Y%m%d_%H%M).tar.gz" paths=() path
  for path in "$RUN_DIR" "$TUNE_DIR" "$CMP_DIR" "$ARTICLE_META" "$LOG_DIR"; do
    if [ -e "$path" ]; then
      paths+=("$path")
    fi
  done
  log "Gói kết quả (không gồm thư mục intermediate, file .jsonl và bộ nhớ Bước 2)"
  tar -czf "$out" --exclude='*/intermediate' --exclude='*.jsonl' --exclude='*.tmp' "${paths[@]}"
  log "Đã ghi $out ($(du -h "$out" | cut -f1)). Tải file này về máy, đặt vào thư mục dự án và giải nén."
}

STAGE="${1:-all}"
log "run_v2.sh $STAGE | python: ${PYCMD[*]} | LIMIT=$LIMIT | log: $LOG"
case "$STAGE" in
  check) stage_check ;;
  memory) stage_memory ;;
  tune) stage_tune ;;
  test) stage_check require-ollama; stage_test ;;
  compare) stage_compare ;;
  results) stage_results ;;
  all)
    stage_check require-ollama
    stage_memory
    stage_tune
    stage_test
    stage_compare
    stage_results
    ;;
  *)
    echo "Bước không hợp lệ: $STAGE (check | memory | tune | test | compare | results | all)" >&2
    exit 2
    ;;
esac
log "Xong: $STAGE"
