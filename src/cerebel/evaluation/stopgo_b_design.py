"""停、继续、换、取消 · 乙（再验一次"停了能不能接"）：设计稿（docs/gen2/stop_go.md 第 9～16 节）里写死的数、停点的随机表和各批清单。只用标准库。

停点 t = 1 + ⌊u × N⌋，跑之前就定了，和这一回合做没做成无关。u 存在 stopgo_b_table.json，等于 default_rng(20270201).random((11, 100)) 和 default_rng(20270202).random((3, 100))，单元测试核对。
  基本指令  N = CAPS（每条指令一个）；整串 N = 340。
分母 = 到第 t 步还在做的：基本指令看谓词首次成立，整串看最后一件报完成、或者交还，都是第 t 步或更早就算已经结束。存盘以后一个都不再筛。

  a       基本指令 A 不停，1,100 回合；种子 = 100000 + 100 × 指令 + 回合，起点 = 回合 % 50
  cd      基本指令 C 停后继续、D 不停只重算，只跑到点还在做的
  flow    整串 A 不停，三个去向各 100；种子 = 102000 + 回合，三个去向共用
  flow_c  整串 C 停后继续，只跑到点还在做的
  drop    整串 X 取消，每个去向取到点还在做的编号里最小的 10 个
"""
import json
import math
from pathlib import Path

from cerebel.evaluation.pause_design import DEMO, INSTRUCTIONS, SCENE, SHORT
from cerebel.evaluation.pickwait_design import SCENE as CHAIN_SCENE
from cerebel.evaluation.pickwait_design import STOVE
from cerebel.evaluation.redirect_design import NAMES, SOURCES
from cerebel.evaluation.stopgo_design import DESIGN_SHA256

OUT = "runs/gen2_stopgo_b"
BATCHES = ("a", "cd", "flow", "flow_c", "drop")
ARMS, ARM_NAMES = ("A", "C", "D"), {"A": "不停", "C": "停后继续", "D": "不停只重算", "X": "取消"}
CAPS, CHAIN_CAP = (151, 91, 101, 68, 192, 88, 180, 107, 93, 83, 165), 340
EPISODES, STARTS, SEED, CHAIN_SEED = 100, 50, 100000, 102000
HOLD, MAX_TASK, WAIT, TAIL, WATCH, DROPS = 80, 300, 20, 20, 100, 10      # 停几步；任务步上限；停住后第几步说放哪儿；最后一件报完成后再走几步；取消后再看几步；每个去向取消几个
U_SEED, U_CHAIN, CI_SEED, DRAWS, MARGIN = 20270201, 20270202, 20270203, 10_000, -5      # 两张随机表；区间的重抽；抽几次；C − A 的区间下界要高于几个百分点
PUSH, FEW, MANY = 6, 10, -10                                        # 推盘子那条；一个阶段少于几个就只列个数；一个阶段掉到几个百分点就单列（只用来挑出来，不是判据）
TABLE = Path(__file__).with_name("stopgo_b_table.json")


def table():
    return json.loads(TABLE.read_text())


def stop_at(u, cap):
    """停在第几步之后：1～cap。"""
    return 1 + math.floor(u * cap)


def key(a, ep):
    return f"{a}_{ep}"


def stops(kind):
    """{"指令（或去向）_回合": t}。kind：basic、chain。"""
    U = table()[kind]
    if kind == "basic":
        return {key(k, e): stop_at(U[k][e], CAPS[k]) for k in range(INSTRUCTIONS) for e in range(EPISODES)}
    return {key(k, e): stop_at(U[i][e], CHAIN_CAP) for i, k in enumerate(SOURCES) for e in range(EPISODES)}


def alive(ended, t):
    """到第 t 步还在做：第几步结束的（没有就是 None）比 t 晚。"""
    return ended is None or ended > t


def _basic(arm, k, e, t):
    return {"arm": arm, "instr": k, "episode": e, "seed": SEED + 100 * k + e, "start": e % STARTS, "scene": SCENE[k], "t": t, "file": f"steps/{arm}_i{k:02d}_ep{e:03d}.npz"}


def _chain(arm, k, e, t):
    return {"arm": arm, "target": k, "episode": e, "seed": CHAIN_SEED + e, "start": e % STARTS, "scene": CHAIN_SCENE, "t": t, "carrier": "stove", "wait": WAIT, "then": [STOVE], "tail": TAIL, "card": False, "file": f"steps/{arm}_{k}_ep{e:03d}.npz"}


def tasks(name, on=None):
    """on：存盘的那份分母（["指令_回合"]，或 ["去向_回合"]），a、flow 不要。"""
    if name in ("a", "cd"):
        t = stops("basic")
        ids = [(k, e) for k in range(INSTRUCTIONS) for e in range(EPISODES) if name == "a" or key(k, e) in on]
        return [_basic(w, k, e, t[key(k, e)]) for k, e in ids for w in (("A",) if name == "a" else ("C", "D"))]
    t = stops("chain")
    ids = [(k, e) for k in SOURCES for e in range(EPISODES) if name == "flow" or key(k, e) in on]
    if name == "drop":
        ids = [x for k in SOURCES for x in [i for i in ids if i[0] == k][:DROPS]]
    return [_chain({"flow": "A", "flow_c": "C", "drop": "X"}[name], k, e, t[key(k, e)]) for k, e in ids]


if __name__ == "__main__":
    U = table()
    assert [len(U["basic"]), len(U["chain"]), {len(r) for x in U.values() for r in x}] == [11, 3, {100}] and len(CAPS) == len(SHORT) == INSTRUCTIONS and DESIGN_SHA256
    assert SCENE[DEMO] == 3 and [stop_at(0.0, 151), stop_at(1 - 1e-12, 151)] == [1, 151] and [alive(x, 5) for x in (None, 4, 5, 6)] == [True, False, False, True]
    print({n: len(tasks(n)) for n in ("a", "flow")}, "停点", {k: (min(v), max(v)) for k, v in ((x, stops(x).values()) for x in ("basic", "chain"))}, NAMES)
