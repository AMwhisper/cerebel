#!/bin/bash
# 结构重构的核对：用逐步摘要（CEREBEL_TRACE，见 envs/libero/scene.py）录一组短运行。
#   scripts/refactor/run_golden.sh <输出目录>
#   scripts/refactor/check_golden.sh <参考目录> <输出目录>     # 逐步对比
# 参考在重构前的代码上录（runs/refactor_golden/ref，不进 git）；之后每个提交录一份新的再对比。
# 各脚本的命令行参数在整个重构期间不变，所以这个脚本前后通用。
# Python：默认用当前环境的 python（先 conda activate cerebel），也可以用环境变量 PYTHON 指定。
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
OUT=$1
mkdir -p "$OUT"
PY=${PYTHON:-python}
CK=runs/libero/names_aug_objaug/ep0100.pt          # 默认中间层
run() {  # run <名字> <脚本> <参数...>：后台运行，摘要写到 <名字>.trace，结果目录 <名字>/
  local name=$1; shift
  rm -f "$OUT/$name.trace"
  CEREBEL_TRACE="$OUT/$name.trace" $PY -u "$@" --out "$OUT/$name" > "$OUT/$name.log" 2>&1 &
}
for c in C1 C2 C3 C4; do
  run chain_$c scripts/run_chain.py --ckpt $CK --chain $c --reposition --episodes 5 --video_every 100
done
run chain_C3_reissue scripts/run_chain.py --ckpt $CK --chain C3 --reposition --on_timeout reissue --episodes 5 --video_every 100
run chain_task3 scripts/run_chain.py --ckpt $CK --chain task3 --episodes 5 --video_every 100
# 观测变换的两条路径（诊断用），用做过 50 回合的模型，方便与已有结果对照
run chain_C4_resetunmoved scripts/run_chain.py --ckpt runs/libero/names/ep0100.pt --chain C4 --reposition --reset_unmoved \
    --episodes 5 --video_every 100
run chain_C3_resetobjs scripts/run_chain.py --ckpt runs/libero/names_aug/ep0100.pt --chain C3 --reposition \
    --reset_unmoved_objects --episodes 5 --video_every 100
run upper_scripted_C1 scripts/run_upper.py --client scripted --ckpt runs/libero/names/ep0100.pt --chain C1 --reposition \
    --episodes 5 --video_every 100
run eval_0_4_6 scripts/eval_libero.py --ckpt $CK --instr 0,4,6 --episodes 3 --videos 1
wait
if grep -lE "Traceback|Error" "$OUT"/*.log; then echo "有运行出错，见上面的日志"; exit 1; fi
echo "全部完成：$OUT"
