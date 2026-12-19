#!/bin/bash
# 训练冒烟：固定种子、短训练（300 步），记录每步 loss、10 个归一化缓冲区、验证 loss、最终权重摘要。
#   scripts/refactor/train_smoke.sh <输出目录>
#   python scripts/refactor/train_trace_diff.py <参考目录> <输出目录>
# 两组：不加增强；加 A′ + 物体变体（覆盖变体文件的读取与合并）。配置与默认中间层相同（--object_names）。
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
OUT=$1
mkdir -p "$OUT"
PY=${PYTHON:-python}
AUG="data/cerebel/libero_goal_states_aug.hdf5 data/cerebel/libero_goal_states_objaug.hdf5"
for name in train_noaug train_aug; do
  if [ -e "$OUT/$name" ]; then echo "$OUT/$name 已存在，换一个输出目录"; exit 1; fi
done
COMMON="--object_names --epochs 1 --max_steps 300 --seed 0"
$PY -u scripts/train_libero.py $COMMON --out "$OUT/train_noaug" --loss_trace "$OUT/train_noaug.jsonl" > "$OUT/train_noaug.log" 2>&1 &
$PY -u scripts/train_libero.py $COMMON --aug $AUG --out "$OUT/train_aug" --loss_trace "$OUT/train_aug.jsonl" > "$OUT/train_aug.log" 2>&1 &
wait
if grep -lE "Traceback|Error" "$OUT"/train_*.log; then echo "有运行出错，见上面的日志"; exit 1; fi
echo "全部完成：$OUT"
