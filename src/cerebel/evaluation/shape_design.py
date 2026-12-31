"""认整个形状（X）：设计稿（docs/gen2/shape.md 前半）和登记里写死的数、方向表、各批清单，都是跑批这边用的。只用标准库。核对那边另有一份，从设计原文、登记和旧记录里推，见 shape_stats.py。

W（照眼睛走）的第二版，只换眼睛里的一条规矩；别的数照 W 的 see_design.py，这里不重写。三格照 W：here、moved、slide。只有“碗放盘子”那一句（#9）
四支：truth 真值；shape 新看图；see 旧看图（W 的规矩、W 的类、W 的眼睛）；fed 镜像、新的眼睛都开着，喂真值，只拿来核对
几批：main 1,400；gone 半路没了 40；none 一开始就没有 10；check 喂真值 30；old 老编号的真值 30；time 单进程计时 10
跑的次序分九份（PARTS）：滑的向量读这一批同编号的 moved_truth，所以那 200 局先跑
唯一的键是相对输出根目录的完整路径。清单里旧记录、向量的路径都从仓库根目录写；换了输出根目录，用 located 换过去。
"""
import json
from functools import cache
from pathlib import Path

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import walk_design as wd

DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/shape.md", "d197544656e5094c1d0acefc2a4e10332ee84ffb748590acb023969014395cab", 19661
OUT, W, N = "runs/gen2_shape", "runs/gen2_see", "runs/gen2_walk"
SEALS = {"runs/gen2_see_seal.sha256": (1833, "7a0725b1145ae1ae7d86bc01ec2481cd271ccfa13df5b623dd8d2f1912ae3aec"),      # 旧记录的封存清单：几个文件，清单自己的
         "runs/gen2_again_seal_walk.sha256": (3616, "4a837a2787b42029099c4bf32eebf18caafaab10ad8fba6e88feafdf3a0503b0")}
HERE, MOVED, SLIDE = CELLS = ("here", "moved", "slide")
TRUTH, SHAPE, SEE, FED = ARMS = ("truth", "shape", "see", "fed")
NEW_EYE = (SHAPE, FED)                                              # 开着镜像和新的眼睛的；旧看图开的是 W 的
MAIN, GONE, NONE, CHECK, OLD, TIME = BATCHES = ("main", "gone", "none", "check", "old", "time")
INSTR, START, IDS, FIRST, AGED = 9, 400, range(400, 600), range(400, 410), range(200, 210)      # 哪一句；新编号从几号起；正式的；核对用的；老编号
WHOLE = (400, 401)                                                  # 三格新看图的，整张彩色也存
TABLE, ANGLE_SEED = Path(__file__).with_name("shape_table.json"), 20280301      # 开局就挪的方向：2π × default_rng(20280301).random((200, 10))，第（编号 − 400）行
JOBS = {"blind": 14, "shape": 3, "see": 3}                          # 看真值的、新看图的、旧看图的，最多几个进程
FULL_DISK, HOURS = 15e9, 3.0
MEMORY = ("here_see_ep260", "here_see_ep261")                       # 少占显存那一条重画哪两局（W 的），接着看
PARTS = {                                                           # 份 → (哪一批, 哪几项)；照这个次序跑
    "old": (OLD, lambda t: True), "time": (TIME, lambda t: True), "moved": (MAIN, lambda t: (t["cell"], t["arm"]) == (MOVED, TRUTH)), "truth": (MAIN, lambda t: t["cell"] != MOVED and t["arm"] == TRUTH),
    "check": (CHECK, lambda t: True), "shape": (MAIN, lambda t: t["arm"] == SHAPE), "see": (MAIN, lambda t: t["arm"] == SEE), "gone": (GONE, lambda t: True), "none": (NONE, lambda t: True)}


@cache
def table():
    return json.loads(TABLE.read_text())


def angles(e):
    """开局就挪：这个编号的候选方向（弧度），照次序试。400 以前的照 N 的表。"""
    return table()[e - START] if e >= START else wd.angles(INSTR, ad.GOAL, e)


def vector(e):
    """拿起才滑：滑的向量从哪一局读。"""
    return f"{OUT}/{MAIN}/steps/{MOVED}_{TRUTH}_ep{e:03d}.npz" if e >= START else f"{N}/walk/steps/goal_walk_i09_ep{e:03d}.npz"


def task(batch, cell, arm, e):
    """种子、起点照 J 的 align_design.task；slow 是 W 那只钟的，都不晚。"""
    t = ad.task(ad.GOAL if cell == MOVED else ad.HERE, "again", INSTR, e)
    return t | {"batch": batch, "cell": cell, "arm": arm, "slide": ad.GOAL if cell == SLIDE else None, "after": 0 if cell == SLIDE else None, "vector": vector(e) if cell == SLIDE else None, "slow": 0, "file": f"steps/{cell}_{arm}_ep{e:03d}.npz"}


def tasks(batch):
    if batch == MAIN:
        return [task(batch, c, w, e) for c in CELLS for w in (TRUTH, SHAPE) for e in IDS] + [task(batch, SLIDE, SEE, e) for e in IDS]
    if batch in (CHECK, OLD):
        return [task(batch, c, FED if batch == CHECK else TRUTH, e) for c in CELLS for e in (FIRST if batch == CHECK else AGED)]
    if batch in (GONE, NONE, TIME):
        return [task(batch, HERE, SHAPE, e) for e in (range(400, 440) if batch == GONE else FIRST)]
    raise KeyError(batch)


def part(name):
    """→ (哪一批, 清单里的哪几项)。"""
    b, mine = PARTS[name]
    return b, [t for t in tasks(b) if mine(t)]


def group(t):
    """要开哪一种进程。"""
    return {TRUTH: "blind", SEE: "see"}.get(t["arm"], "shape")


def path(t):
    return f"{t['batch']}/{t['file']}"


def located(t, base):
    """输出根目录不是登记的那个的时候，这一批自己的向量到那边去读。"""
    v = t["vector"]
    return t | {"vector": f"{base}{v[len(OUT):]}"} if v and v.startswith(OUT + "/") else t


if __name__ == "__main__":
    n = {b: len(tasks(b)) for b in BATCHES}
    keys = {path(t) for b in BATCHES for t in tasks(b)}
    assert n == {MAIN: 1400, GONE: 40, NONE: 10, CHECK: 30, OLD: 30, TIME: 10} and len(keys) == 1520 and sum(len(part(p)[1]) for p in PARTS) == 1520, n
    assert len(table()) == 200 and all(len(r) == ad.TRIES for r in table()) and len({(t["seed"], t["start"]) for t in tasks(MAIN)}) == 200
    print(n, "一共", len(keys))
