"""C3 第二步（"open the middle drawer of the cabinet"）逐回合分析（只读）：按酒瓶实际高度分组、失败分类。

    python scripts/c3_world.py runs/libero/names/chain_C3_ep0100_n50_s0_report_repo_world ...   # 每个模型一个结果目录
    python scripts/c3_world.py <目录> ... --episodes                  # 另外逐回合列出阶段 2 的失败

输入是 run_chain.py 的 results.json，需要逐步记录 world（设施关节、夹爪、物体位姿）、traj、contacts、route_geom。
只统计阶段 1 完成、进入了阶段 2 的回合；"阶段 2 开始" = 移位结束、策略开始动的那一步（policy2_start）。

分组  酒瓶在阶段 2 开始时的实际高度：> HIGH_Z（1.10 米）= 仍在酒架上，否则 = 在桌上（桌面上约 0.90，酒架上约 1.16）。
      不用"移位后'把酒瓶放到酒架上'的完成谓词"分组：谓词不成立的回合里有不少酒瓶仍斜躺在酒架上。
      在酒架上时酒瓶从不是立着的：谓词成立时倾斜约 59°，不成立时约 60~90°（倾斜 = 物体 z 轴与竖直方向的夹角）。
失败类型（依次判断，阶段 2 失败的回合；实现在 cerebel.evaluation.failures）：
  拉开不足          中层抽屉拉开过 ≥ PULLED（2 厘米），但没到 open 门槛（约 14 厘米）
  中层抽屉处没拉开  机械臂碰中层抽屉（面板或把手）≥ TOUCH_STEPS（20 步）
  停在上层抽屉      碰上层抽屉 ≥ TOUCH_STEPS 步
  离开柜子          以上都不是
另记  早接触 = 策略开始后不到 EARLY（50）步就碰到柜子（与 route_metrics.py 相同）；
      合爪 = 两指间距（两指关节位置之差）< CLOSED（2 厘米）。训练示教"打开中层抽屉"里两指间距最小 3.9 厘米，从不合爪。
逐回合另列：中层 / 上层 / 下层抽屉的最大拉开量，末端离中层把手（随抽屉移动）的最近距离及当时的高度差，
            阶段 2 开始时酒瓶的位置与倾斜，阶段 2 中各物体的最大位移，合爪时最近的物体。
"""
import argparse
import collections
import json
import os

import numpy as np

from cerebel.evaluation.failures import FIRST_INSTR, KINDS, episode   # 逐回合统计与失败分类（规则见该模块）


def load(run_dir):
    r = json.load(open(os.path.join(run_dir, "results.json")))
    assert r["plan"][0][0] == FIRST_INSTR, f"{run_dir} 不是 C3"
    if not r["episodes"] or "world" not in r["episodes"][0]:
        raise SystemExit(f"{run_dir} 没有 world 记录（run_chain.py 在 160fbf6 之后才记录），需要重跑")
    return [x for x in map(episode, r["episodes"]) if x is not None]


def frac(g):
    return f"{sum(x['success'] for x in g)}/{len(g)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")                              # run_chain.py 的结果目录（含 results.json）
    ap.add_argument("--episodes", action="store_true")
    args = ap.parse_args()
    print(f"| 结果目录 | 酒瓶在酒架上 | 其中谓词成立 | 其中谓词不成立 | 在桌上 | 架上倾斜（谓词成立 / 不成立，中位） | 早接触（架上 / 桌上） |")
    print("|---|---|---|---|---|---|---|")
    data = {}
    for d in args.runs:
        xs = data[d] = load(d)
        hi = [x for x in xs if x["high"]]
        lo = [x for x in xs if not x["high"]]
        tp = [x["bottle_tilt"] for x in hi if x["pred"]]
        tn = [x["bottle_tilt"] for x in hi if not x["pred"]]
        med = lambda t: f"{np.median(t):.0f}°" if t else "—"
        print(f"| `{d}` | {frac(hi)} | {frac([x for x in hi if x['pred']])} | {frac([x for x in hi if not x['pred']])} | {frac(lo)} "
              f"| {med(tp)} / {med(tn)} | {sum(x['early'] for x in hi)}/{len(hi)} / {sum(x['early'] for x in lo)}/{len(lo)} |")
    print(f"\n| 结果目录 | 阶段 2 失败 | " + " | ".join(KINDS) + " | 早接触 | 合爪 | 成功回合里合爪 |")
    print("|---|---|" + "---|" * len(KINDS) + "---|---|---|")
    for d, xs in data.items():
        f = [x for x in xs if not x["success"]]
        k = collections.Counter(x["kind"] for x in f)
        print(f"| `{d}` | {len(f)}（架上 {sum(x['high'] for x in f)}） | " + " | ".join(str(k[c]) for c in KINDS)
              + f" | {sum(x['early'] for x in f)} | {sum(x['closed'] for x in f)} | {sum(x['closed'] for x in xs if x['success'])}/{len(xs) - len(f)} |")
    if args.episodes:
        for d, xs in data.items():
            print(f"\n== {d}：阶段 2 失败的回合")
            for x in xs:
                if x["success"]:
                    continue
                print(f"  ep {x['ep']:2d} {x['kind']:8s} 酒瓶{'架上' if x['high'] else '桌上'}（谓词{'成立' if x['pred'] else '不成立'}，"
                      f"倾斜 {x['bottle_tilt']:.0f}°） | 拉开 中 {x['mid_max']:.1f} 上 {x['top_max']:.1f} 下 {x['bot_max']:.1f} 厘米"
                      f" | 离中层把手最近 {x['handle_d']:.1f} 厘米（第 {x['handle_t']} 步，高 {x['handle_dz']:+.1f}）"
                      f" | 碰 中 {x['touch_mid']} 上 {x['touch_top']} 步，第一次 {x['first_contact']}"
                      f" | 合爪 {x['close_at']} | 物体位移 {x['moved']}")


if __name__ == "__main__":
    main()
