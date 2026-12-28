"""对准（J）：设计稿（docs/gen2/align.md 前半）和登记里写死的数、挪动方向的表、各批清单。只用标准库。

三种场景 × 三种做法，同一个编号的种子、起点、设施摆放都一样：
  here  原位            now 现在、stop 只停、align 对准
  thing 挪了要抓的      now、align（#1、#2、#7）
  goal  挪了目的地      now、align（#7 挪碗、#9 挪盘子）；#7 的 now 多跑 200 个，只给第 1 问用
种子 = 300000 + 1000 × 指令 + 编号；起点 = 编号 % 50。方向的角度存在 align_table.json："指令_挪哪样"（0 要抓的，1 目的地）→ [编号][第几个候选]，
等于 2π × default_rng(20270401).random((11, 400, 2, 10)) 里用得到的那些，单元测试核对。

  old    12 个回归：gen2_feel 的 A，四条指令各取编号 0、1、2，用新的类、做法选"现在"，照那时的手续重跑
  here   原位三支，4,000 回合
  moved  挪了的四支，2,200 回合
"""
import json
from pathlib import Path
from typing import NamedTuple

from cerebel.evaluation import feel_design as fd
from cerebel.evaluation.pause_design import BOTTLE, BOWL, CHEESE, PLATE, SCENE, SHORT, STARTS

DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/align.md", "a279b2046c250817700b74a1b8f732c8dbfa60724f3cc203002569a835a39429", 17983
OUT, OLD = "runs/gen2_align", "runs/gen2_feel"
BATCHES = ("old", "here", "moved")
HERE, THING, GOAL = "here", "thing", "goal"
NOW, STOP, ALIGN = "now", "stop", "align"
LAYOUTS, WAYS = {HERE: "原位", THING: "挪了要抓的", GOAL: "挪了目的地"}, {NOW: "现在", STOP: "只停", ALIGN: "对准"}
COOK, TOP = "flat_stove_1_cook_region", "wooden_cabinet_1_top_side"


class Job(NamedTuple):
    thing: str                                                      # 要抓的
    goal: str                                                       # 目的地：一样东西，或者设施上的一个标记点
    sites: tuple                                                    # 目的地是设施的：这件设施的标记点，一起减；是东西的，空着
    old: tuple                                                      # 两个老地方（米）：要抓的 x, y；目的地 x, y


mm = lambda *v: tuple(x / 1000 for x in v)
JOBS = {1: Job(BOWL, COOK, (COOK, "flat_stove_1_default_site"), (mm(-89.64, -0.62), mm(-260.24, 210.23))),
        2: Job(BOTTLE, TOP, (TOP, "wooden_cabinet_1_top_region", "wooden_cabinet_1_middle_region", "wooden_cabinet_1_bottom_region"), (mm(-200.37, -49.06), mm(25.98, -255.14))),
        7: Job(CHEESE, BOWL, (), (mm(-49.70, 130.59), mm(-85.62, 1.56))),
        9: Job(BOWL, PLATE, (), (mm(-90.76, -0.09), mm(48.57, -19.22)))}
INSTR = tuple(JOBS)
WHO = {THING: (1, 2, 7), GOAL: (7, 9)}                              # 每种挪法跑哪几条

MANY, FEW, SEED, STEP = 400, 200, 300_000, 1000
SHIFT, SETTLE, TRIES, Z_TOL = 0.05, 10, 10, 0.01                    # 挪多远（米）；落稳几步；几个候选；高度变化要小于几米
NEAR, SLOW, LEAST, MOST = 0.002, 0.001, 20, 40                      # 到位：离目标小于几米，这一步走了不到几米；最少、最多停几步
LIFT, LIFT_MIN, GRIP_MIN, HIGH, WAIT, CHUNK = 0.03, 0.015, 0.002, 0.08, 8, 8      # 拿起来；掉回去；拿着的开度；升到多高、满几步就能挪；一口几步
MAX_TASK, TEN = 300, 10
ANGLE_SEED, CI_SEED, DRAWS = 20270401, 20270402, 10_000
WEAK, STRONG, PAIRS, SPREAD = 0.2, 0.3, 50, 25                      # 第 1 问：上界小于它写弱；下界大于它写强；至少几对、几个起点
NEAR_BY, USEFUL, HARMLESS = -10, 0, -5                              # 三条判据：离原位·现在；比同布局的现在；原位不带坏。区间下界要高于几个百分点
LEAN_MM, LEAN_DEG = 2.0, 3.0                                        # 登记 j：原位时正挨着被挪那样的，许它变多少
BUMP_MM, BUMP_DEG = 20.0, 30.0                                      # 别的东西被碰到
GONE = 0.08                                                         # 掉了：张爪以前，东西相对手的位置比拿起来那一刻变了几米以上
OLD_N = 3
TABLE = Path(__file__).with_name("align_table.json")


def runs():
    """[(场景, 做法, {指令: 几个编号})]。"""
    every = lambda n: dict.fromkeys(INSTR, n)
    return [(HERE, NOW, every(MANY)), (HERE, STOP, every(FEW)), (HERE, ALIGN, every(MANY)), (THING, NOW, dict.fromkeys(WHO[THING], FEW)), (THING, ALIGN, dict.fromkeys(WHO[THING], FEW)),
            (GOAL, NOW, {7: MANY, 9: FEW}), (GOAL, ALIGN, dict.fromkeys(WHO[GOAL], FEW))]


def arm(layout, way):
    return f"{layout}_{way}"


def arms(k, e):
    """这个编号该有哪几支。"""
    return [arm(a, w) for a, w, n in runs() if e < n.get(k, 0)]


def angles(k, layout, e):
    """这个编号这样挪的候选方向（弧度），照次序试。"""
    return json.loads(TABLE.read_text())[f"{k}_{int(layout == GOAL)}"][e]


def moved(k, layout):
    """挪的是哪样东西；原位没有。"""
    return {HERE: None, THING: JOBS[k].thing, GOAL: JOBS[k].goal}[layout]


def loose(k):
    """这条指令里能动的：先要抓的，后目的地。"""
    return (JOBS[k].thing,) if JOBS[k].sites else (JOBS[k].thing, JOBS[k].goal)


def task(layout, way, k, e):
    """arm = A：停和继续由对准的类自己喊，run_basic 从头到尾不喊；t 没有。"""
    return {"arm": "A", "layout": layout, "way": way, "instr": k, "episode": e, "seed": SEED + STEP * k + e, "start": e % STARTS, "scene": SCENE[k], "t": None, "file": f"steps/{layout}_{way}_i{k:02d}_ep{e:03d}.npz"}


def tasks(name):
    if name == "old":
        return [t for t in fd.tasks("a") if t["instr"] in INSTR and t["episode"] < OLD_N]
    if name in ("here", "moved"):
        return [task(a, w, k, e) for a, w, n in runs() if (a == HERE) == (name == "here") for k in n for e in range(n[k])]
    raise KeyError(name)


if __name__ == "__main__":
    n = {b: len(tasks(b)) for b in BATCHES}
    assert n == {"old": 12, "here": 4000, "moved": 2200} and STARTS == 50 and len(SHORT) == 11, n
    assert len({(t["layout"], t["way"], t["seed"]) for b in ("here", "moved") for t in tasks(b)}) == 6200
    print(n, "种子", min(t["seed"] for t in tasks("here")), "～", max(t["seed"] for t in tasks("here")))
