#!/bin/bash
# 对比两次 run_golden.sh 的逐步摘要（参考目录里的每个 .trace 都要在新目录里找到同名文件）。
#   scripts/refactor/check_golden.sh <参考目录> <新目录>
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
REF=$1; NEW=$2
args=()
for f in "$REF"/*.trace; do args+=("$f" "$NEW/$(basename "$f")"); done
${PYTHON:-python} "$ROOT/scripts/refactor/trace_diff.py" "${args[@]}"
