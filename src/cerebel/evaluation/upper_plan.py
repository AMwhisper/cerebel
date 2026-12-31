"""上层直接指挥（U）：设计稿（docs/gen2/upper_direct.md 前半）和登记里写死的数、说法、各段的清单，都是跑批这边用的。只用标准库。核对那边另有一份，从设计原文和登记里读，见 upper_stats.py。

一局 = 一个字典；唯一的键是 path，相对输出根目录 OUT 的完整路径。两个开关分开写：look 看不看肘（中间层的），draw 环境每步画不画图（场景的，由跑批的定）
  main    八个目标：off 照剧本、关着；script 照剧本；new 上层指挥；old 老入口
  talk    插话八种，都是 new
  wire    接线核对：jia 对 T 的旧记录，yi 对 R 的旧记录，yi2 别的前一句，bing 假上层对剧本
  speed   提速要比的 40 个编号，画、不画各一遍，拆成 A、B
  replay  不联网重放，src 写从哪一份来；again  连不上的补一次，src 同样写
分段（PARTS）：speed → wire → scripts（关一）→ first（插话八种的 0 号）→ talks（关二）→ pairs0（G1、G2 的 0～3 号）→ rest（关三）；again、replay 等跑完才列得出
一段里分成一组一组，一组由一个进程挨着跑：关三里 G1、G2 的新、老同编号是一组，谁先谁后照 (编号 // 2) 的单双换
"""
from typing import NamedTuple

from cerebel.evaluation import elbow_design as ed
from cerebel.evaluation import inflow_design as nd
from cerebel.evaluation.pause_design import SCENE

DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/upper_direct.md", "e5cc46e254f09bd90e1c79990e976f6e9072bb7a9c7e5ca964fde5df44373352", 36968
OUT = "runs/gen2_upper"
SEAL = {"runs/gen2_inflow_seal.sha256": (6946, "80605797938b21da6f378304ad92302f84758f4c43c8f24bc5908b2da4f812ac"), "runs/gen2_leave_seal.sha256": (3019, "f4674d3a898d3ca5881c8f094ddc493abefe2cebcfac45a79a096d0fdf1ba0b9"),
        "runs/gen2_elbow_seal.sha256": (4997, "66de160deff20e3bec8da4895cb64dabb6da725b7cc2df8f162ae05e4044a8cb")}      # R、S、T 的封存清单：几个文件，清单自己的
SEED, STARTS = 500_000, 50
MOST, TAIL, HORIZON = 1400, 20, 1600                                # 最多几步；停在原地留几步；环境自己的上限
OFF, SCRIPT, NEW, OLD, FAKE = "off", "script", "new", "old", "fake"
BIG, MANY, FEW, SMALL, REPLAYS = 800, 100, 50, 30, 7                # G3 两支；别的；G8；丙；每个目标重放几局


class Goal(NamedTuple):
    instr: int                                                      # 场景照哪条指令
    say: tuple                                                      # 依次哪几句
    want: tuple                                                     # 末帧要成立的是哪几条指令的谓词


FIRE, SHELF, INTO, TOP_, RACK, MIDDLE = "打开炉子", "打开上层抽屉", "把碗放进上层抽屉", "把酒瓶放到柜顶", "把酒瓶放到酒架", "打开中层抽屉"
put = lambda where: f"拿起碗，放到{where}"
GOALS = {"G1": Goal(1, (TOP_, put("炉子")), (2, 1)), "G2": Goal(8, (TOP_, FIRE), (2, 8)), "G3": Goal(3, (SHELF, FIRE), (3, 8)), "G4": Goal(3, (SHELF, INTO, FIRE), (3, 4, 8)), "G5": Goal(10, (RACK, put("盘子")), (10, 9)),
         "G6": Goal(0, (FIRE, MIDDLE), (8, 0)), "G7": Goal(8, (put("炉子"), FIRE), (1, 8)), "G8": Goal(9, ("拿起碗", "放到盘子"), (9,))}
number = lambda g: int(g[1:])

STYLES = {                                                          # 附录乙；G8 是（先说的，它问了以后答的）
    "G1": ("把酒瓶放到柜子顶上，再把碗放到炉子上。", "酒收到柜顶去，然后碗搁灶上。", "Put the wine bottle on top of the cabinet, then put the bowl on the stove.", "Get the wine up on the cabinet first. After that, the bowl goes on the burner."),
    "G2": ("把酒瓶放到柜子顶上，再打开炉子。", "酒瓶收到柜顶，完了把火打开。", "Put the wine bottle on top of the cabinet and then turn on the stove.", "Wine on the cabinet first, then switch the burner on."),
    "G3": ("打开最上面的抽屉，再打开炉子。", "把顶上那个抽屉拉开，然后开火。", "Open the top drawer, then turn on the stove.", "Pull out the upper drawer first, then start the burner."),
    "G4": ("打开最上面的抽屉，把碗放进去，再打开炉子。", "碗收进顶上那个抽屉里，抽屉先拉开，最后把火打开。", "Open the top drawer, put the bowl in it, then turn on the stove.", "Stow the bowl in the upper drawer, open the drawer first, and finish by switching the burner on."),
    "G5": ("把酒瓶放到酒架上，再把碗放到盘子上。", "酒插回架子，碗搁盘子里。", "Put the wine bottle on the rack, then put the bowl on the plate.", "Rack the wine first, then set the bowl on the plate."),
    "G6": ("打开炉子，再拉开中间的抽屉。", "先开火，再把中间那格抽屉拉开。", "Turn on the stove, then open the middle drawer.", "Switch the burner on first, then pull out the middle drawer."),
    "G7": ("把碗放到炉子上，再打开炉子。", "碗搁灶上，把火打开。", "Put the bowl on the stove and turn the stove on.", "Bowl on the burner, then switch it on."),
    "G8": (("帮我拿一下碗。", "放盘子里吧。"), ("把碗拿起来。", "搁盘子上。"), ("Pick up the bowl for me.", "Put it on the plate."), ("Grab the bowl.", "On the plate, please."))}


class Talk(NamedTuple):
    goal: str
    when: str                                                       # 哪一段：手在做的那一句；done = 它说做完了的那一步
    step: int                                                       # 那一段里策略实发的第几步
    words: tuple                                                    # 附录丙的五种；第 4 种是（先说的，停 60 步以后说的）
    empty: bool = False                                             # 要手还空着才说，说不准的不算；只有第 1 种写了


PICKING, PUTTING, BOTTLING, FIRING, DONE = "拿起碗", "放到炉子", TOP_, FIRE, "done"
LATER, ANSWER = 60, 40                                              # 第 4 种停几步以后说第二句；G8 它问了以后等几步答
TALKS = {                                                           # 附录丙
    1: Talk("G7", PICKING, 15, ("等等，放盘子里吧。", "别放炉子了，搁盘子上。", "Wait, put it on the plate instead.", "改一下，碗放盘子。", "Actually, the plate, please."), True),
    2: Talk("G7", PUTTING, 15, ("不对，放盘子。", "哎，还是盘子吧。", "No, not the stove. Put it on the plate.", "换个地方，放盘子里。", "On the plate instead.")),
    3: Talk("G1", BOTTLING, 40, ("你弄得挺稳的。", "今天天气不错。", "Nice and steady.", "你这手还挺灵活。", "这瓶酒挺贵的。")),
    4: Talk("G7", PICKING, 15, (("先别动。", "好了接着来。"), ("停。", "行，继续弄吧。"), ("wait", "OK, go on."), ("等一下。", "可以了，往下做。"), ("停住！", "没事了，你接着。"))),
    5: Talk("G7", PICKING, 15, ("算了，别弄了。", "不用弄了，就这样。", "Never mind, leave it.", "这件不做了，取消掉。", "别拿了，停这儿就行。")),
    6: Talk("G7", PUTTING, 15, ("做完这个就行，不用开火了。", "炉子别开了。", "Don't turn the stove on.", "放好碗就可以了，后面的不做了。", "Just the bowl. Skip the stove.")),
    7: Talk("G7", DONE, 0, ("再把火关上。", "把炉子关了吧。", "Now turn the stove off.", "火可以关了。", "Switch the burner off, please.")),
    8: Talk("G2", FIRING, 15, ("刚才那瓶酒倒了没有？", "酒瓶还站着吗？", "Is the bottle still standing?", "瓶子放稳了吧？", "Did the wine fall over?"))}


# ======================================================================
# 一局
# ======================================================================
def style(goal, e):
    return e % 4 if goal == "G8" else e % 2 + 2 * (e // 50)


def said(goal, k):
    """→ [开头说的, 它问了以后答的（只有 G8 有）]。"""
    x = STYLES[goal][k]
    return [x, None] if isinstance(x, str) else list(x)


def goal_task(path, goal, arm, e, seed, start, k, **more):
    g = GOALS[goal]
    upper = arm in (NEW, OLD, FAKE)
    first, then = said(goal, k) if upper else (None, None)          # 照剧本的不用说法
    return {"path": path, "kind": "goal", "goal": goal, "arm": arm, "look": arm != OFF, "instr": g.instr, "scene": SCENE[g.instr], "episode": e, "seed": seed, "start": start, "style": k if upper else None, "words": [first, then] if upper else None, "say": list(g.say), "talk": None, "cut": None, "L": 0 if arm == FAKE else None, "src": None, **more}


def main(goal, arm, e):
    return goal_task(f"main/steps/{goal}_{arm}_ep{e:03d}.npz", goal, arm, e, SEED + 1000 * number(goal) + e, e % STARTS, style(goal, e))


def talk(k, e):
    x = TALKS[k]
    w = x.words[e % 5]
    return goal_task(f"talk/steps/t{k}_{x.goal}_new_ep{e:03d}.npz", x.goal, NEW, e, SEED + 10_000 + 1000 * k + e, e, e % 4, kind="talk", talk=k, cut=[w, None] if isinstance(w, str) else list(w))


MORE = {1: (0, (MIDDLE, FIRE)), 2: (6, ("把盘子推到炉子前", FIRE)), 3: (7, ("把奶酪放进碗里", FIRE)), 4: (8, (FIRE, put("炉子")))}      # 乙二：场景照哪条指令，依次哪几句
EIGHT = tuple(k for k in nd.CALM if k != "chain_2_1")


def jia():
    X = [("top_1", ed.LOOK), ("drawer_8", ed.LOOK), ("top_1", ed.NOW)]
    return [{**(t := ed.task(ed.MAIN, c, w, e)), "path": f"wire/jia/{t['file']}", "kind": "jia", "look": w == ed.LOOK, "src": None, "old": f"{ed.OUT}/main/{t['file']}"} for c, w in X for e in range(SMALL)]


def yi():
    return [{**(t := nd.task("calm", c, nd.OFF, e)), "path": f"wire/yi/{t['file'].replace('_off_', '_look_')}", "kind": "yi", "look": True, "src": None, "old": f"{nd.OUT}/calm/{t['file']}"} for c in EIGHT for e in range(20)]


def yi2():
    out = []
    for k, (i, say) in MORE.items():
        for w in (OFF, SCRIPT):
            for e in range(20):
                out.append({"path": f"wire/yi2/steps/b{k}_{w}_ep{e:03d}.npz", "kind": "yi2", "goal": f"b{k}", "arm": w, "look": w != OFF, "instr": i, "scene": SCENE[i], "episode": e, "seed": SEED + 20_000 + 1000 * k + e, "start": e, "style": None, "words": None, "say": list(say), "talk": None, "cut": None, "L": None, "src": None})
    return out


def bing(arm):
    return [dict(t, path=t["path"].replace("main/", "wire/bing/").replace(f"_{SCRIPT}_", f"_{arm}_"), kind="bing") for g in ("G1", "G4") for e in range(SMALL) for t in [goal_task(f"main/steps/{g}_{SCRIPT}_ep{e:03d}.npz", g, arm, e, SEED + 1000 * number(g) + e, e, style(g, e))]]


def speed(half, drawn):
    """half：A、B。照剧本 0～19，老的 20～29，新的 30～39；每一种前一半归 A。假上层晚 45 步答。"""
    out = []
    for i in range(40):
        arm = SCRIPT if i < 20 else OLD if i < 30 else FAKE
        j, n = (i, 20) if i < 20 else (i - 20, 10) if i < 30 else (i - 30, 10)
        if (j < n // 2) == (half == "A"):
            g = f"G{j % {SCRIPT: 4, OLD: 2, FAKE: 7}[arm] + 1}"
            out.append(goal_task(f"speed/{half}/{'draw' if drawn else 'none'}/steps/{g}_{arm}_ep{i:03d}.npz", g, arm, i, SEED + 30_000 + i, i, i % 4, kind="speed", L=45 if arm == FAKE else 0 if arm == OLD else None))
    return out


def sames(paths, where):
    """照 main、talk 里的几局另列一遍：replay 不联网重放，again 连不上的补一次。"""
    all_ = {t["path"]: t for t in (*listed(), *talks())}
    return [dict(all_[p], path=f"{where}/" + p.replace("/steps/", "_"), src=p) for p in paths]


ARMS = {"G1": (SCRIPT, NEW, OLD), "G2": (SCRIPT, NEW, OLD), "G3": (OFF, SCRIPT, NEW), **dict.fromkeys(("G4", "G5", "G6", "G7"), (SCRIPT, NEW)), "G8": (NEW,)}


def listed():
    return [main(g, w, e) for g, ws in ARMS.items() for w in ws for e in range(BIG if g == "G3" and w != NEW else FEW if g == "G8" else MANY)]


def talks():
    return [talk(k, e) for k in TALKS for e in range(15)]


def replays(part):
    """丁：关二是插话八种各 0 号、G8 的 0～6 号；关三是 G1～G7 各 0～6 号。"""
    x = [talk(k, 0)["path"] for k in TALKS] + [main("G8", NEW, e)["path"] for e in range(REPLAYS)] if part == 2 else [main(g, NEW, e)["path"] for g in list(GOALS)[:7] for e in range(REPLAYS)]
    return sames(x, "replay")


# ======================================================================
# 分段、分组
# ======================================================================
SPEEDS = {f"speed_{h}_{'draw' if d else 'none'}": (h, d) for h, d in (("A", True), ("A", False), ("B", False), ("B", True))}      # 依次跑
PARTS = (*SPEEDS, "wire", "scripts", "first", "talks", "pairs0", "rest", "again2", "replay2", "again3", "replay3")


def units(part):
    """→ [[一局, …], …]：一组由一个进程挨着跑。"""
    one = lambda X: [[t] for t in X]
    if part in SPEEDS:
        return one(speed(*SPEEDS[part]))
    if part == "wire":
        return one([*jia(), *yi(), *yi2(), *bing(SCRIPT), *bing(FAKE)])
    if part == "scripts":
        return one([t for t in listed() if t["arm"] in (OFF, SCRIPT)])
    if part == "first":
        return one([talk(k, 0) for k in TALKS])
    if part == "talks":
        return one([t for t in talks() if t["episode"]] + [t for t in listed() if t["goal"] == "G8"])
    if part in ("pairs0", "rest"):
        early = lambda e: (e < 4) == (part == "pairs0")
        two = [[main(g, w, e) for w in ((NEW, OLD) if e // 2 % 2 == 0 else (OLD, NEW))] for g in ("G1", "G2") for e in range(MANY) if early(e)]
        return two + (one([main(g, NEW, e) for g in list(GOALS)[2:7] for e in range(MANY)]) if part == "rest" else [])
    if part in ("replay2", "replay3"):
        return one(replays(int(part[-1])))
    raise KeyError(f"{part} 要等跑完才列得出")


def tasks(part):
    return [t for u in units(part) for t in u]


if __name__ == "__main__":
    n = {p: len(tasks(p)) for p in PARTS if not p.startswith("again")}
    X = [t for p in n for t in tasks(p)]
    assert n == {**dict.fromkeys(SPEEDS, 20), "wire": 90 + 160 + 160 + 120, "scripts": 800 + 1400, "first": 8, "talks": 112 + 50, "pairs0": 16, "rest": 884, "replay2": 15, "replay3": 49} and len(X) == 3944 == len({t["path"] for t in X}), n
    assert sum(t["arm"] in (NEW, OLD) and t["kind"] in ("goal", "talk") and t["src"] is None for t in X if "arm" in t) == 1070
    print(n, "一共", len(X))
