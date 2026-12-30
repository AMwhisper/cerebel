"""放完先退开（S）：设计稿（docs/gen2/leave.md 前半）和登记里写死的数、每一格的剧本、两批清单，都是跑批这边用的。只用标准库。核对那边另有一份，从设计原文和登记里读，见 leave_stats.py。

甲 check，先看接得对不对，和 R 关着的旧记录逐位比，0～29 号
  chain_2_1 的 now、leave；wait_1、wait_5、swap_9、chain_9_2 只有 leave（不该动的）
乙 main，有没有用，600～799 号
  六格的 now、leave；top_1 另加 open（只松手）、half（抬 6 厘米），只描述
种子 = 300000 + 1000 × 场景用的那条指令 + 编号，起点 = 编号 % 50，照 R。唯一的键是相对输出根目录的完整路径。
"""
from typing import NamedTuple

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import inflow_design as nd
from cerebel.evaluation.align_design import BOTTLE, BOWL, HERE, PLATE
from cerebel.evaluation.pause_design import SCENE

DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/leave.md", "d2b5f7a820a1b884f8b15d00e1ee84866b525bbc3d5984be7123148a5ef38b40", 20263
OUT, OLD = "runs/gen2_leave", f"{nd.OUT}/calm"
SEAL = {"runs/gen2_inflow_seal.sha256": (6946, "80605797938b21da6f378304ad92302f84758f4c43c8f24bc5908b2da4f812ac")}      # 旧记录的封存清单：几个文件，清单自己的
CHECK, MAIN = BATCHES = ("check", "main")
NOW, LEAVE, LET_GO, HALF = "now", "leave", "open", "half"
PAUSE, TAIL, MOST = 80, nd.TAIL, nd.MOST                            # 没人说话的那一格等几步；最后一句做完再走几步；整局最多几步
FEW, FROM, MANY = 30, 600, 200                                      # 甲每格几局；乙从几号起、每格每支几个
FIRE, BOTTLE_UP, STOVE, DISH = nd.FIRE, nd.BOTTLE_, nd.put(nd.STOVE_), nd.put(nd.PLATE_)
DRAWER, IN_DRAWER, RACK = "打开上层抽屉", "把碗放进上层抽屉", "把酒瓶放到酒架"
LOOSE = {1: (BOWL,), 2: (BOTTLE,), 9: (BOWL, PLATE), 10: (BOTTLE,), 3: (), 8: ()}      # 场景那条指令里能动的，开局各平移 0。前三条照 align_design.loose，后三条照同一条规矩补（登记，补的读法第 1 条）


class Cell(NamedTuple):
    name: str
    scene: int                                                      # 用哪条指令的场景、起点、种子
    say: tuple                                                      # 依次说的话
    free: tuple                                                     # 剧本要动的，碰倒不看
    pause: int = 0                                                  # 报做完以后，过几步才说下一句
    stop: str = ""                                                  # 不按停；这两样是 R 的剧本要看的
    then: str = ""


CELLS = {"top_1": Cell("瓶·碗炉", 1, (BOTTLE_UP, STOVE), (BOTTLE, BOWL)), "top_9": Cell("瓶·碗盘", 9, (BOTTLE_UP, DISH), (BOTTLE, BOWL, PLATE)), "top_8": Cell("瓶·开炉", 8, (BOTTLE_UP, FIRE), (BOTTLE,)),
         "pause_1": Cell("瓶·等·碗炉", 2, (BOTTLE_UP, STOVE), (BOTTLE, BOWL), PAUSE), "drawer_8": Cell("抽屉·碗·开炉", 3, (DRAWER, IN_DRAWER, FIRE), (BOWL,)), "rack_1": Cell("酒架·碗炉", 10, (RACK, STOVE), (BOTTLE, BOWL))}
WAYS = {CHECK: {"chain_2_1": (NOW, LEAVE), **dict.fromkeys(("wait_1", "wait_5", "swap_9", "chain_9_2"), (LEAVE,))}, MAIN: {k: (NOW, LEAVE, LET_GO, HALF) if k == "top_1" else (NOW, LEAVE) for k in CELLS}}


def cell(batch, key):
    return CELLS[key] if batch == MAIN else nd.CALM[key]


def task(batch, key, way, e):
    k = cell(batch, key).scene
    return {"batch": batch, "cell": key, "way": way, "layout": HERE, "instr": k, "episode": e, "seed": ad.SEED + ad.STEP * k + e, "start": e % ad.STARTS, "scene": SCENE[k], "file": f"steps/{key}_{way}_ep{e:03d}.npz"}


def tasks(name):
    ids = range(FEW) if name == CHECK else range(FROM, FROM + MANY)
    return [task(name, key, way, e) for key, ways in WAYS[name].items() for way in ways for e in ids]


if __name__ == "__main__":
    n = {b: len(tasks(b)) for b in BATCHES}
    keys = {f"{b}/{t['file']}" for b in BATCHES for t in tasks(b)}
    assert n == {"check": 180, "main": 2800} and len(keys) == 2980 and all(LOOSE[k] == ad.loose(k) for k in (1, 2, 9)), n
    print(n, "；".join(c.name for c in CELLS.values()), "种子", min(t["seed"] for t in tasks(MAIN)), "～", max(t["seed"] for t in tasks(MAIN)))
