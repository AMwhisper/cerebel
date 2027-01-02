"""碗也靠看（Y）：设计稿（docs/gen2/pair.md 前半）和登记里写死的数、几张表、各批清单，都是跑批这边用的。只用标准库。核对那边另有一份，从设计原文、登记和旧记录里推，见 pair_stats.py。

认整个形状（X）以后，碗也换成看的；别的数照 W 的 see_design.py、X 的 shape_design.py，这里不重写。只有“碗放盘子”那一句（#9）
五格：here 原位；bowl 碗开局就挪；reach 去抓的路上碗滑开；moved 盘子开局就挪；slide 拿起才滑盘子
四支：truth 真值；ideal 完美的眼睛（真位置，可是一样晚、一样补、一样不给转角，别的填老地方）；pair 看图；fed 眼睛开着，喂真值，只拿来核对
几批：main 1,500；check 喂真值 100；gone_bowl、gone_plate 半路没了 各 40；none_bowl、none_plate 一开始就没有 各 10；old 老编号的真值 30；time 单进程计时 10。另有 ref 示教第 0 帧 48 张，不走，不算局
跑的次序分几份（PARTS）：滑的向量读这一批同编号开局就挪的真值，所以那两格先跑
唯一的键是相对输出根目录的完整路径。清单里旧记录、向量的路径都从仓库根目录写；换了输出根目录，用 located 换过去。
"""
import json
from functools import cache
from pathlib import Path

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import shape_design as xd

DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/pair.md", "c8a31136fe33367e155b15c9fbd16f27f311bff7581fe38ba42715db644c269c", 22395
OUT, X = "runs/gen2_pair", "runs/gen2_shape"
SEALS = {"runs/gen2_shape_seal.sha256": (1689, "0e30b62140c75fcff369b0b220bf8ff837e83d11fa07d53dc16b5bfe2f99a50d")}      # 旧记录的封存清单：几个文件，清单自己的
RAW, STATES = "data/LIBERO-datasets/libero_goal/put_the_bowl_on_the_plate_demo.hdf5", "data/cerebel/libero_goal_states.hdf5"      # 示教的原始文件、训练用的
DATA = {RAW: "e69528b0cf10dfc59b20698e12ec2affc03f3887309034d3eb74cac3ec929406", STATES: "3980378d414bac15db6960ad8788082a4b7e3e0028c886c569c432cf3204f690"}
SKILL, LEFT_OUT = "put_the_bowl_on_the_plate", ("demo_32", "demo_38")      # 训练时不用的两条
BOWL, PLATE = "bowl", "plate"                                       # 两样的短名，次序固定：碗在前
NAMES = ("black bowl", "plate")                                     # 问的七个词里要的两个
HERE, MUG, REACH, MOVED, SLIDE = CELLS = ("here", "bowl", "reach", "moved", "slide")
TRUTH, IDEAL, PAIR, FED = ARMS = ("truth", "ideal", "pair", "fed")
EYED, BY_EYE = (PAIR, FED), (PAIR, IDEAL)                           # 开着镜像、眼睛的；中间层听眼睛的
MAIN, CHECK, OLD, TIME = "main", "check", "old", "time"
GONE = {"gone_bowl": BOWL, "gone_plate": PLATE}
NONE = {"none_bowl": BOWL, "none_plate": PLATE}
BATCHES = (MAIN, CHECK, *GONE, *NONE, OLD, TIME)
INSTR, START, IDS, FIRST, FED_IDS, LOST_IDS, AGED = 9, 800, range(800, 900), range(800, 810), range(800, 820), range(800, 840), range(400, 410)
WHOLE = (800, 801)                                                  # 五格看图的，整张彩色也存
AFTER = {REACH: 10, SLIDE: 0}                                       # 第几步以后起滑；拿着走的从真的拿起来那一步数
DROP = 11                                                           # 碗半路没了：执行第几步以前藏
UNDER = {BOWL: (0.05, 0.0, -0.0015), PLATE: (0.05, 0.0, 0.0026)}    # 藏的地方，桌子底下的地上，朝向不变（碗怎么试的见专题）
TABLE, ANGLE_SEED = Path(__file__).with_name("pair_table.json"), 20280401      # 开局就挪的方向：2π × default_rng(20280401).random((100, 2, 20))，第（编号 − 800）行，0 是碗、1 是盘子
HAND = Path(__file__).with_name("pair_hand.json")                   # 手的三个外框，毫米
PLACES = Path(__file__).with_name("pair_places.json")               # 开跑以前从示教第 0 帧量的三张表：参考点 c，碗、盘子的朝向，别的东西的老地方
JUNK = 20280403                                                     # 核对真值没漏用的乱码
LONG, SHORT, REOPEN = "here_see_ep260", "here_see_ep261", {50: BOWL, 120: PLATE}      # 编码共用那一条看哪两局，第几张只重开哪一样
JOBS = {"blind": 14, "eye": 3}
FULL_DISK, HOURS, FULL_CARD = 10e9, 2.0, 21000                      # 硬盘、估的时间、整张显卡（MB）
CORES, WATCH = 3.0, 60                                              # 计时：别的程序平均占不到几个核；开跑前看几秒
PARTS = {"old": (OLD, lambda t: True), "time": (TIME, lambda t: True), "offsets": (MAIN, lambda t: t["arm"] == TRUTH and t["cell"] in (MUG, MOVED)), "truth": (MAIN, lambda t: t["arm"] == TRUTH and t["cell"] not in (MUG, MOVED)), "ideal": (MAIN, lambda t: t["arm"] == IDEAL), "check": (CHECK, lambda t: True),
         "pair": (MAIN, lambda t: t["arm"] == PAIR), **{b: (b, lambda t: True) for b in (*GONE, *NONE)}}


@cache
def table():
    return json.loads(TABLE.read_text())


@cache
def boxes():
    """[手掌、左指、右指][下、上][x, y, z]，毫米。"""
    return [[v["下"], v["上"]] for v in (json.loads(HAND.read_text())["外框"][k] for k in ("手掌", "左指", "右指"))]


@cache
def places():
    """{"c": [碗, 盘子] 毫米, "Q0": [碗, 盘子] xyzw, "obj_pos", "obj_quat", "site_pos", "fixture_qpos": 老地方}。"""
    return json.loads(PLACES.read_text())


def angles(cell, e):
    """开局就挪：这个编号的候选方向（弧度），照次序试。老编号照 X 的表。"""
    return xd.angles(e) if e < START else table()[e - START][int(cell == MOVED)]


def vector(cell, e):
    """滑的向量从哪一局读：去抓的读碗挪了的那一局，拿着走的读盘子挪了的。老编号照 X。"""
    if e < START:
        return xd.vector(e)
    return f"{OUT}/{MAIN}/steps/{MUG if cell == REACH else MOVED}_{TRUTH}_ep{e:03d}.npz"


def task(batch, cell, arm, e):
    """种子、起点照 J 的 align_design.task。hide：藏哪一样。"""
    t = ad.task({MUG: ad.THING, MOVED: ad.GOAL}.get(cell, ad.HERE), "again", INSTR, e)
    slides = cell in AFTER
    return t | {"batch": batch, "cell": cell, "arm": arm, "slide": {REACH: ad.THING, SLIDE: ad.GOAL}.get(cell), "after": AFTER.get(cell), "vector": vector(cell, e) if slides else None, "hide": (GONE | NONE).get(batch), "file": f"steps/{cell}_{arm}_ep{e:03d}.npz"}


def tasks(batch):
    if batch == MAIN:
        return [task(batch, c, w, e) for c in CELLS for w in (TRUTH, IDEAL, PAIR) for e in IDS]
    if batch == CHECK:
        return [task(batch, c, FED, e) for c in CELLS for e in FED_IDS]
    if batch == OLD:
        return [task(batch, c, TRUTH, e) for c in (HERE, MOVED, SLIDE) for e in AGED]
    if batch in GONE or batch in NONE or batch == TIME:
        return [task(batch, HERE, PAIR, e) for e in (LOST_IDS if batch in GONE else FIRST)]
    raise KeyError(batch)


def part(name):
    """→ (哪一批, 清单里的哪几项)。"""
    b, mine = PARTS[name]
    return b, [t for t in tasks(b) if mine(t)]


def group(t):
    """要开哪一种进程。"""
    return "eye" if t["arm"] in EYED else "blind"


def path(t):
    return f"{t['batch']}/{t['file']}"


def demos():
    """量三张表的 48 条示教。"""
    return [f"demo_{i}" for i in range(50) if f"demo_{i}" not in LEFT_OUT]


def ref_path(d):
    return f"ref/steps/demo_{int(d[5:]):02d}.npz"


def located(t, base):
    """输出根目录不是登记的那个的时候，这一批自己的向量到那边去读。"""
    v = t["vector"]
    return t | {"vector": f"{base}{v[len(OUT):]}"} if v and v.startswith(OUT + "/") else t


if __name__ == "__main__":
    n = {b: len(tasks(b)) for b in BATCHES}
    keys = {path(t) for b in BATCHES for t in tasks(b)}
    assert n == {MAIN: 1500, CHECK: 100, "gone_bowl": 40, "gone_plate": 40, "none_bowl": 10, "none_plate": 10, OLD: 30, TIME: 10} and len(keys) == 1740 and sum(len(part(p)[1]) for p in PARTS) == 1740, n
    assert len(table()) == 100 and all(len(r) == 2 and len(a) == len(b) == 20 for r in table() for a, b in [r]) and len({(t["seed"], t["start"]) for t in tasks(MAIN)}) == 100 and len(demos()) == 48
    print(n, "一共", len(keys))
