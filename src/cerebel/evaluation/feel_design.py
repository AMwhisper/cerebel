"""继续时把手感还回去（I）：设计稿（docs/gen2/resume_feel.md 前半）和登记里写死的数、停点的随机表、各批清单。只用标准库。

四支，到第 t 个任务步为止完全一样：
  A 不停；C 停 80 步再继续；E 同 C，继续以后第一口换成"停以前的手、现在的物体"；D 不停只重算（只有 #6 跑）
停点 t = 1 + ⌊u × N⌋，跑以前就定了，和这一回合做没做成无关；N 用 stopgo_b_design.CAPS。u 存在 feel_table.json，等于 default_rng(20270321).random((11, 400))，#6 用 400 列，别的 10 条用前 50 列，单元测试核对。
种子 = 200000 + 1000 × 指令 + 编号；起点 = 编号 % 50。

  old   33 个回归：stopgo_b 那一批的 C，每条指令里到点还在做的、编号最小的 3 个，用新的类、开关关着重跑
  a     A：#6 400 个，别的 10 条各 50 个
  cde   只跑到点还在做的：#6 跑 C、D、E，别的跑 C、E
  zero  门槛（直线距离）设成 0 的 E：每条指令一个，不进任何分母
"""
import json
from pathlib import Path

from cerebel.evaluation import stopgo_b_design as gd
from cerebel.evaluation.pause_design import DEMO, INSTRUCTIONS, PLATE, SCENE, SHORT
from cerebel.evaluation.stopgo_b_design import CAPS, HOLD, MAX_TASK, STARTS, alive, key, stop_at

DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/resume_feel.md", "f8cec2af90b2fae1c676f5cb111dab919f332745a6ae470ec0b8a87595c961a1", 12057
OUT, OLD = "runs/gen2_feel", "runs/gen2_stopgo_b"
BATCHES = ("old", "a", "cde", "zero")
ARM_NAMES = {"A": "不停", "C": "现在的继续", "E": "新的继续", "D": "不停只重算"}
PUSH, REST = 6, tuple(k for k in range(INSTRUCTIONS) if k != 6)      # 推盘子；别的 10 条
MANY, FEW, SEED, STEP = 400, 50, 200_000, 1000                      # #6 几个编号；别的几个；种子的基数；每条指令隔多少
FAR, TURN = 0.02, 10.0                                              # 挪太多：直线大于几米，或者转角大于几度
U_SEED, CI_SEED, DRAWS = 20270321, 20270322, 10_000
ENOUGH, MARGIN = 150, -5                                            # 接触组至少几对；第二条的区间下界要高于几个百分点
CHUNK, WINDOW, UP, BACK = 8, 60, 0.03, 0.001                        # 一口几步；继续以后看几步；手升高几米算抬离；手指变了不到几米的不算
OLD_N = 3
TABLE = Path(__file__).with_name("feel_table.json")


def count(k):
    """这条指令跑几个编号。"""
    return MANY if k == PUSH else FEW


def table():
    return json.loads(TABLE.read_text())


def stops():
    """{"指令_编号": t}。"""
    U = table()
    return {key(k, e): stop_at(U[k][e], CAPS[k]) for k in range(INSTRUCTIONS) for e in range(count(k))}


def _task(arm, k, e, t, **more):
    return {"arm": arm, "instr": k, "episode": e, "seed": SEED + STEP * k + e, "start": e % STARTS, "scene": SCENE[k], "t": t, "file": f"steps/{arm}_i{k:02d}_ep{e:03d}.npz", **more}


def arms(k):
    """到点还在做的，另外跑哪几支。"""
    return ("C", "D", "E") if k == PUSH else ("C", "E")


def tasks(name, on=None):
    """on：a 不要；cde 是存盘的分母（["指令_编号"]）；zero 是挑出来的那几个；old 是 stopgo_b 那一批的分母。"""
    t = stops()
    if name == "a":
        return [_task("A", k, e, t[key(k, e)]) for k in range(INSTRUCTIONS) for e in range(count(k))]
    ids = [tuple(map(int, x.split("_"))) for x in on]
    if name == "cde":
        return [_task(w, k, e, t[key(k, e)]) for k, e in sorted(ids) for w in arms(k)]
    if name == "zero":
        return [_task("E", k, e, t[key(k, e)], far=0.0) for k, e in sorted(ids)]
    if name == "old":
        old = gd.stops("basic")
        return [gd._basic("C", k, e, old[key(k, e)]) for k in range(INSTRUCTIONS) for e in sorted(e for i, e in ids if i == k)[:OLD_N]]
    raise KeyError(name)


if __name__ == "__main__":
    U = table()
    assert len(U) == INSTRUCTIONS == len(CAPS) == len(SHORT) and {len(r) for r in U} == {MANY} and (HOLD, MAX_TASK, DEMO, PLATE) == (80, 300, 4, "plate_1") and alive(None, 5)
    T = tasks("a")
    print(len(T), "个 A，种子", T[0]["seed"], "～", T[-1]["seed"], "；停点", {k: (min(v), max(v)) for k in (PUSH, 0) for v in [[t["t"] for t in T if t["instr"] == k]]})
