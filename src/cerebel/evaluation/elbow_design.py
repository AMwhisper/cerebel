"""看一眼肘（T）：设计稿（docs/gen2/elbow.md 前半）和登记里写死的数、两批清单，都是跑批这边用的。只用标准库。核对那边另有一份，从设计原文和登记里读，见 elbow_stats.py。

甲 check，先看接得对不对，和 S 的旧记录逐位比
  瓶·碗炉 600～629 号，五支各 30；抽屉·碗·开炉 7 局，只有 look（旧记录里都离开过两次）。种子照 S：300000 + 1000 × 场景 + 编号
乙 main，有没有用：六格各四支，0～199 号。种子换新的一段：400000 + 1000 × 场景 + 编号
格子、剧本、开局平移 0 的是哪几样都照 S（leave_design）。起点 = 编号 % 50。唯一的键是相对输出根目录的完整路径。
"""
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import leave_design as ld
from cerebel.evaluation.pause_design import SCENE

DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/elbow.md", "3306c7accede2a96f2101856407898d9bdcfed6c27e46a919e1ab9f1dd3b2e46", 23446
OUT, OLD = "runs/gen2_elbow", f"{ld.OUT}/main"
SEAL = {"runs/gen2_leave_seal.sha256": (3019, "f4674d3a898d3ca5881c8f094ddc493abefe2cebcfac45a79a096d0fdf1ba0b9")}      # 旧记录的封存清单：几个文件，清单自己的
CHECK, MAIN = BATCHES = ("check", "main")
NOW, LEAVE, EARLY, LOOK, BLIND = "now", "leave", "early", "look", "blind"
CELLS, LOOSE, MOST = ld.CELLS, ld.LOOSE, ld.MOST
SEED = {CHECK: ad.SEED, MAIN: 400_000}
FEW, MANY, TWICE = range(600, 630), range(200), (612, 630, 631, 666, 728, 742, 765)      # 甲瓶·碗炉每支哪几号；乙每格每支哪几号；甲抽屉那 7 局
IDS = {CHECK: {("top_1", w): FEW for w in (NOW, LEAVE, BLIND, LOOK, EARLY)} | {("drawer_8", LOOK): TWICE}, MAIN: {(c, w): MANY for c in CELLS for w in (NOW, LEAVE, EARLY, LOOK)}}


def task(batch, key, way, e):
    k = CELLS[key].scene
    return {"batch": batch, "cell": key, "way": way, "layout": ad.HERE, "instr": k, "episode": e, "seed": SEED[batch] + ad.STEP * k + e, "start": e % ad.STARTS, "scene": SCENE[k], "file": f"steps/{key}_{way}_ep{e:03d}.npz"}


def tasks(name):
    return [task(name, key, way, e) for (key, way), ids in IDS[name].items() for e in ids]


if __name__ == "__main__":
    n = {b: len(tasks(b)) for b in BATCHES}
    keys = {f"{b}/{t['file']}" for b in BATCHES for t in tasks(b)}
    assert n == {"check": 157, "main": 4800} and len(keys) == 4957, n
    for b in BATCHES:
        print(b, n[b], "种子", min(t["seed"] for t in tasks(b)), "～", max(t["seed"] for t in tasks(b)))
