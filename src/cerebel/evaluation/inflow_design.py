"""接进流程（R）：设计稿（docs/gen2/in_flow.md 前半）和登记里写死的数、每一格的剧本、五批清单，都是跑批这边用的。只用标准库。核对那边另有一份，从设计原文和旧记录里推，见 inflow_stats.py。

甲，先看接得对不对，和旧记录逐位比
  off     关着，走真正的装配和传话，把 gen2_entry_b_fix4/replay 的不停、停后继续、换各 30 局重放一遍
  single  开着，放进 P 的接线：原位四条各前 10 个，去抓第 10 步起滑、拿起来就滑的五格各前 20 个
  apart   开着，放进 gen2_feel/a 那次的接线：不在表里的 #0、#3、#4、#6、#8、#10 各前 5 个
乙，流程里有没有用，两支只差外面套哪一层：off 新入口现在的样子，on 开着
  calm    什么都没挪，9 格，各 0～199 号
  moved   挪了 5 厘米，15 格，各 0～99 号
种子 = 300000 + 1000 × 场景用的那条指令 + 编号，起点 = 编号 % 50，故意和 J、N、P 重的。甲的文件名沿用源批的；唯一的键是"批/文件名"。
"""
from typing import NamedTuple

from cerebel.evaluation import again_design as gd
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import entry_b_design as eb
from cerebel.evaluation import feel_design as fd
from cerebel.evaluation.align_design import GOAL, HERE, INSTR, THING

DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/in_flow.md", "41327dc9e9b3a5b232d5fe7122ece9a12f836aecf743848e15cca78b685ca135", 23413
OUT, ENTRY, FEEL, P, N, J = "runs/gen2_inflow", f"{eb.OUT}/replay", "runs/gen2_feel/a", gd.OUT, gd.N, gd.J
SEALS = {"runs/gen2_again_seal_walk.sha256": (3616, "4a837a2787b42029099c4bf32eebf18caafaab10ad8fba6e88feafdf3a0503b0"), "runs/gen2_align_seal.sha256": (6253, "27d1e47f49f684712f99938acf16cc2585f6a47566477583942f70ce3b9433f9"),
         "runs/gen2_late_seal_again.sha256": (7491, "0096c089a86beedf460336ce5db4814903c7aeff076978d3bc336b587e5c7d3f"), "runs/gen2_inflow_seal_feel.sha256": (916, "33033bf6b32f1da31e0e7c5660afcbd1dc16266814720c10b96d8078771c92d8"),
         "runs/gen2_inflow_seal_entry.sha256": (151, "df1b8fe9eb8aff0592e87ace0d561be5863eae11f2dbfcdc8946db4a15150131")}      # 旧记录的封存清单：几个文件，清单自己的
BATCHES = ("off", "single", "apart", "calm", "moved")
FIRST = BATCHES[:3]                                                 # 甲：有一个数不同就停
OFF, ON = "off", "on"
WAIT, HOLD, TAIL, MOST = 80, 80, 20, 980                            # 开始停住以后第几步说放到哪儿；停满几步说继续、换；最后一句做完再走几步；整局最多几步
FAR_STEPS, SWAP_STEPS, NEAR_AFTER, HELD_AFTER = 10, 10, 2, 10       # 走完第几步喊停：手还远的；放到炉子那句的；手第一次近了以后；拿起来以后
CLOSE_BY, PIECES = 0.150, 10                                        # 手离要抓的不到几米算近；一段路分几步滑完
AFTER_STOP, AFTER_LIFT = 20, 5                                      # 停住以后、拿起来以后，再过几步起滑（下一步是第一段）
CALM_N, MOVED_N = 200, 100
GROUPS, STILL_N, SLIDE_N, APART_N = ("run", "stop", "swap"), 10, 20, 5
APART = (0, 3, 4, 6, 8, 10)
STOVE_, TOP_, PLATE_ = "炉子", "柜顶", "盘子"
FIRE, PICK, BOTTLE_, CHEESE_, BOWL_ = "打开炉子", "拿起碗", "把酒瓶放到柜顶", "把奶酪放进碗里", "碗"
put = lambda where: f"放到{where}"
SAY = {1: put(STOVE_), 2: BOTTLE_, 7: CHEESE_, 9: put(PLATE_)}      # 单句的那几格，怎么说
BOWL, CHEESE, BOTTLE, PLATE = ad.BOWL, ad.CHEESE, ad.BOTTLE, ad.PLATE
THING_OF = {PICK: BOWL, put(STOVE_): BOWL, put(TOP_): BOWL, put(PLATE_): BOWL, BOTTLE_: BOTTLE, CHEESE_: CHEESE}      # 每句要抓的


class Slide(NamedTuple):
    layout: str                                                     # N 的哪种场景：挪抓、挪放
    instr: int                                                      # 哪条指令：向量从这一局的 meta 里读，挪的也是它挪的那样
    when: str                                                       # start 开局就摆好；wait 开始停住等以后；stop 按停以后；lift 第一句的东西真的拿起来以后
    ends: str = ""                                                  # 发过什么就不再滑："" 没有；close 合过爪；let 拿起来以后张过爪；open 张过爪
    line: int = 0                                                   # 看第几句的（从 0 数）


class Cell(NamedTuple):
    name: str
    scene: int                                                      # 用哪条指令的场景、起点、种子
    say: tuple                                                      # 依次说的话
    stop: str                                                       # 什么时候按停："" 不按；far、near、held 在第一句里；swap 在第二句里
    then: str                                                       # 停满以后说什么
    judge: tuple                                                    # 要报做完的是哪几句
    free: tuple                                                     # 剧本要动的，碰倒不看
    slide: Slide = None


GO = "继续"
_wait = lambda where, scene, slide=None: Cell(f"等·{where}" if slide is None or slide.when == "wait" else f"开局·{where}", scene, (PICK, put(where), FIRE), "", "", (put(where),), (BOWL, PLATE) if where == PLATE_ else (BOWL,), slide)
_swap = lambda slide=None: Cell(f"换·{PLATE_}", 9, (PICK, put(STOVE_), FIRE), "swap", f"换成{PLATE_}", (put(PLATE_),), (BOWL, PLATE), slide)
_bottle_bowl = lambda slide=None: Cell("接·瓶碗", 1, (BOTTLE_, put(STOVE_)), "", "", (BOTTLE_, put(STOVE_)), (BOTTLE, BOWL), slide)
_bowl_bottle = lambda slide=None: Cell("接·碗瓶", 2, (put(PLATE_), BOTTLE_), "", "", (put(PLATE_), BOTTLE_), (BOWL, PLATE, BOTTLE), slide)
FREE = {1: (BOWL,), 2: (BOTTLE,), 7: (CHEESE, BOWL), 9: (BOWL, PLATE)}


def _stop(which, k, slide=None):
    return Cell(f"停·{ {'far': '远', 'near': '近', 'held': '拿着'}[which]} #{k}", k, (SAY[k],), which, GO, (SAY[k],), FREE[k], slide)


CALM = {"wait_1": _wait(STOVE_, 1), "wait_5": _wait(TOP_, 1), "wait_9": _wait(PLATE_, 1), "swap_9": _swap(), "chain_2_1": _bottle_bowl(), "chain_9_2": _bowl_bottle(), "near_1": _stop("near", 1), "near_7": _stop("near", 7), "held_9": _stop("held", 9)}
MOVED = {**{f"start_{n}": _wait(w, 1, Slide(THING, 1, "start")) for n, w in ((1, STOVE_), (5, TOP_), (9, PLATE_))}, "wait_9": _wait(PLATE_, 9, Slide(GOAL, 9, "wait")), "swap_9": _swap(Slide(GOAL, 9, "stop", "open", 1)),
         "chain_2_1": _bottle_bowl(Slide(THING, 1, "lift", "close", 1)), "chain_9_2": _bowl_bottle(Slide(THING, 2, "lift", "close", 1)), **{f"far_{k}": _stop("far", k, Slide(THING, k, "stop", "close")) for k in (1, 2, 7)},
         **{f"held_{k}": _stop("held", k, Slide(GOAL, k, "stop", "let")) for k in (7, 9)}, **{f"near_{k}": _stop("near", k, Slide(THING, k, "stop", "close")) for k in (1, 2, 7)}}
CELLS = {"calm": CALM, "moved": MOVED}


def moved(s):
    """滑的、摆的是哪样东西。"""
    return ad.moved(s.instr, s.layout)


def source(cell, e, root=N):
    """向量从哪一局读：N 同布局、同指令、同编号的边走边对。"""
    return f"{root}/walk/steps/{cell.slide.layout}_walk_i{cell.slide.instr:02d}_ep{e:03d}.npz"


def task(batch, key, way, e):
    """layout：开局怎么摆，给 N 的 place 用。"""
    c = CELLS[batch][key]
    k = c.scene
    return {"batch": batch, "cell": key, "way": way, "layout": c.slide.layout if c.slide and c.slide.when == "start" else HERE, "instr": k, "episode": e, "seed": ad.SEED + ad.STEP * k + e, "start": e % ad.STARTS, "scene": ad.SCENE[k], "file": f"steps/{key}_{way}_ep{e:03d}.npz"}


def tasks(name):
    if name == "off":
        return [dict(t, batch=name, group=t["batch"], old=f"{ENTRY}/{t['file']}") for t in eb.tasks("replay") if t["batch"] in GROUPS]
    if name == "single":
        return [t for t in gd.tasks("still") if t["episode"] < STILL_N] + [t for t in gd.tasks("main") if t["way"] == gd.AGAIN and t["episode"] < SLIDE_N]
    if name == "apart":
        return [t for t in fd.tasks("a") if t["instr"] in APART and t["episode"] < APART_N]
    return [task(name, key, way, e) for key in CELLS[name] for way in (OFF, ON) for e in range(CALM_N if name == "calm" else MOVED_N)]


def old_of(name, t):
    """甲的一局，和哪个旧记录比。"""
    return t["old"] if name == "off" else f"{P}/{'main' if t['slide'] else 'still'}/{t['file']}" if name == "single" else f"{FEEL}/{t['file']}"


if __name__ == "__main__":
    n = {b: len(tasks(b)) for b in BATCHES}
    assert n == {"off": 90, "single": 140, "apart": 30, "calm": 3600, "moved": 3000} and len({f"{b}/{t['file']}" for b in BATCHES for t in tasks(b)}) == 6860 and set(INSTR) == set(SAY), n
    print(n, "；".join(f"{c.name}" for b in CELLS.values() for c in b.values()))
