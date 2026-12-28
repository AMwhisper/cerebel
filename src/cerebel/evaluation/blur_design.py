"""看偏（K）：设计稿（docs/gen2/blur.md 前半）和登记里写死的数、偏的方向的表、各批清单，都是跑批这边用的。只用标准库。核对那边另有一份，从设计原文里读，见 blur_stats.py。

看偏 e 毫米 = 四样能动的东西、三件设施，看到的水平位置各朝自己的一个方向偏 e 毫米，整局不变；同一件设施的标记点一起偏。
角度 = 2π × default_rng(20270501).random((11, 400, 7))，三维是指令、编号、哪一样（SEVEN 的次序）；向量 =（e / 1000）×（cos, sin）米。用得到的四条指令存在 blur_table.json：指令 → [编号][哪一样]，单元测试和重新生成的比。
种子、起点、挪的方向、摆场景都照对准（J）的同一个编号，一对一配对；对照是 J 封存的原批，只读。

  zero   偏 0，36 局，文件名用 J 原来的那一个，和 J 的记录逐位比
  here   原位，4,800 回合：全都偏 10、15、20，只偏要抓的 20，只偏目的地 20
  moved  挪了要抓的 600、挪了目的地 400：全都偏 10、15、20
"""
import json
import math
from pathlib import Path

from cerebel.evaluation import align_design as ad
from cerebel.evaluation.align_design import ALIGN, GOAL, HERE, THING
from cerebel.evaluation.pause_design import BOTTLE, BOWL, CHEESE, PLATE

DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/blur.md", "4f8065a7857d76bba23872ea9c1af7f20347d0e1c5eea58cc3294c4406f6d45a", 14098
OUT, J, SEAL = "runs/gen2_blur", "runs/gen2_align", "runs/gen2_align_seal.sha256"
BATCHES = ("zero", "here", "moved")
ALL = "all"                                                         # 哪些看偏：全都偏；另两样只偏要抓的、只偏目的地，借用 J 的 THING、GOAL
SEVEN = (BOWL, CHEESE, BOTTLE, PLATE, "wooden_cabinet_1", "flat_stove_1", "wine_rack_1")
SITES_OF = {"wooden_cabinet_1": 4, "flat_stove_1": 2, "wine_rack_1": 1}      # 每件设施几个标记点
CELLS = ((HERE, ALL, 10, 400), (HERE, ALL, 15, 400), (HERE, ALL, 20, 200), (HERE, THING, 20, 100), (HERE, GOAL, 20, 100),      # 场景、哪些看偏、几毫米、每条指令几个编号
         (THING, ALL, 10, 50), (THING, ALL, 15, 50), (THING, ALL, 20, 100), (GOAL, ALL, 10, 50), (GOAL, ALL, 15, 50), (GOAL, ALL, 20, 100))
ZERO = {HERE: (3, 64, 121, 378), THING: (3, 64, 121, 178), GOAL: (3, 64, 121, 178)}
ANGLE_SEED = 20270501
TABLE = Path(__file__).with_name("blur_table.json")


def owners(sites):
    """每个标记点归七样里的第几样，按名字开头认；认不出、数目不对就报错。"""
    out = [[i for i, f in enumerate(SEVEN) if i >= 4 and s.startswith(f)] for s in sites]
    if any(len(x) != 1 for x in out) or {f: sum(SEVEN[x[0]] == f for x in out) for f in SITES_OF} != SITES_OF:
        raise ValueError(f"标记点归不到设施上：{list(sites)}")
    return [x[0] for x in out]


def which(k, blur):
    """这条指令、这样看偏，七样里偏哪几样。"""
    if blur == ALL:
        return set(range(7))
    j = ad.JOBS[k]
    if blur == THING:
        return {SEVEN.index(j.thing)}
    if blur == GOAL:
        return {SEVEN.index(j.goal)} if not j.sites else {i for i in range(4, 7) if j.goal.startswith(SEVEN[i])}
    raise KeyError(blur)


def angles(k, e):
    return json.loads(TABLE.read_text())[str(k)][e]


def vectors(k, e, blur, mm):
    """七样各偏多少（米）[7][2]；不偏的是 0。"""
    on = which(k, blur)
    return [[mm / 1000 * math.cos(t), mm / 1000 * math.sin(t)] if i in on else [0.0, 0.0] for i, t in enumerate(angles(k, e))]


def cell(layout, blur, mm):
    return f"{layout}_{blur}{mm}"


def task(layout, blur, mm, k, e):
    """J 的那一项，另加哪些看偏、几毫米。文件名带上这两样；偏 0 的用 J 原来的。"""
    t = ad.task(layout, ALIGN, k, e)
    return dict(t, blur=blur, mm=mm, file=t["file"] if mm == 0 else f"steps/{layout}_{ALIGN}_{blur}{mm}_i{k:02d}_ep{e:03d}.npz")


def who(layout):
    return ad.INSTR if layout == HERE else ad.WHO[layout]


def tasks(name):
    if name == "zero":
        return [task(a, ALL, 0, k, e) for a in ZERO for k in who(a) for e in ZERO[a]]
    if name in ("here", "moved"):
        return [task(a, b, mm, k, e) for a, b, mm, n in CELLS if (a == HERE) == (name == "here") for k in who(a) for e in range(n)]
    raise KeyError(name)


if __name__ == "__main__":
    n = {b: len(tasks(b)) for b in BATCHES}
    every = [t for b in BATCHES for t in tasks(b)]
    assert n == {"zero": 36, "here": 4800, "moved": 1000} and len({t["file"] for t in every}) == len(every), n
    assert owners([f"wooden_cabinet_1_{i}" for i in range(4)] + ["flat_stove_1_a", "flat_stove_1_b", "wine_rack_1_top"]) == [4, 4, 4, 4, 5, 5, 6]
    print(n, "种子", min(t["seed"] for t in every), "～", max(t["seed"] for t in every))
