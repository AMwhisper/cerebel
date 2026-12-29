"""接进流程（R）的核对、数法、判据、预测、报表（设计见 docs/gen2/in_flow.md 第 4～8 节和登记）。离线读逐步记录，不载入中间层；转动用 scipy，为了和正式的逐位相同；只有 feeds 要用 torch 拼五样，叫到的时候才载入。

和跑批那边分开写的，都不从 inflow_design、inflow、runtime/follow、follow_flow 取：
registered  该跑哪些：格子、场景、规模、什么时候说停滑从设计原文和登记读；甲的从旧记录的清单读
Story       照新入口现在的规矩另写的一台状态机：从真的状态、整口动作、谓词、说的话正着推每一步是谁发的、第几口第几个、停住移位的命令、手的状态、报的事、回的话、停在哪、怎么收尾
books       照登记写死的次序另推的账：每一步多加多少、B、S、w、减数、门、认、补量
slides      该滑哪几步、为什么停、平移前后
row_of      一局一行；tests 七条和第六条；report、predictions、reading、lines
时间：环境步从 1 数，按步的数组第 s 步在第 s − 1 行，状态的第 s 行是第 s 步执行之后，第 0 行是起始。
"""
import re
from collections import Counter, deque
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import align_stats as st
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation.align_design import GOAL, HERE, THING
from cerebel.evaluation.entry_design import WIDE
from cerebel.evaluation.follow import mcnemar_exact
from cerebel.evaluation.stopgo_stats import HANDS

DOC = Path(__file__).resolve().parents[3] / "docs/gen2/in_flow.md"
N, J, P, ENTRY, FEEL = "runs/gen2_walk", "runs/gen2_align", "runs/gen2_again", "runs/gen2_entry_b_fix4/replay", "runs/gen2_feel/a"      # 旧记录在哪
OFF, ON = "off", "on"
INSTR = wt.INSTR
SCALE = {}                                                          # 缩小的假批次才用：{设计里的个数: 缩小以后的}
BOWL, CHEESE, BOTTLE, PLATE = st.BODIES
COOK, TOP = ad.COOK, ad.TOP
STOVE_SITES, TOP_SITES = (COOK, "flat_stove_1_default_site"), (TOP, "wooden_cabinet_1_top_region", "wooden_cabinet_1_middle_region", "wooden_cabinet_1_bottom_region")
PICK = "拿起碗"
STOVE, BOTTLE_UP, CAB, CHEESE_IN, DISH, FIRE = "put the bowl on the stove", "put the wine bottle on top of the cabinet", "put the bowl on top of the cabinet", "put the cream cheese in the bowl", "put the bowl on the plate", "turn on the stove"
WHOLE = {"放到炉子": STOVE, "放到柜顶": CAB, "放到盘子": DISH, "打开炉子": FIRE, "把酒瓶放到柜顶": BOTTLE_UP, "把奶酪放进碗里": CHEESE_IN, PICK: PICK}
SHORT = {v: k for k, v in WHOLE.items()}
PLACES = {"炉子": STOVE, "柜顶": CAB, "盘子": DISH}
PUT, CARRIER, CARD = tuple(PLACES.values()), STOVE, "备餐"
PREDS = (STOVE, BOTTLE_UP, CAB, CHEESE_IN, DISH, FIRE)              # follow_pred 每一列是哪一句的
# 新入口现在的规矩里的数，另写一份
CHUNK, TEN, WINDOW, LIFT, LIFT_MIN, GRIP_MIN, REST, UP, LEAST, UP_STEPS, SEED_STEP = 8, 10, 10, 0.03, 0.015, 0.002, 60, 0.06, 0.05, 20, 1_000_000
MOST = {"pick": 300, "put": 240, "other": 300}
SPEED, TURN = 0.05, 0.5                                             # 命令 1 是几米、几弧度
POS_TOL, ANG_TOL, PHASE_MAX, REGION_K, REGION_MIN = 0.005, np.radians(2.0), 60, 3.0, 0.03
STALL_N, STALL_HAND, STALL_THING, STALL_JOINT, LEAST_STOP = 40, 0.02, 0.01, 0.01, 20
# 账
RATE, KEEP, GET, TOP_UP, LITTLE = 0.27 * 0.05, 0.6, 0.4, 0.4, 1e-9
BY_HAND, BY_GOAL, MOVED, FAR, TALL = 0.150, 0.100, 0.001, 0.100, 0.020
PARTS, WIDTH = 10, 79
WHO = ("策略", "停住", "没有活停住", "移位", "停着等", "停满", "抬手", "里面停住")
POLICY, OUTSIDE, STILL, MOVE, WAITED, RESTED, LIFTED, INSIDE = range(8)
SEED_DRAW, DRAWS = 20271102, 10_000
LINE = {"一": ("lo", -5), "二甲": ("lo", 10), "二乙": ("lo", 10), "三": ("lo", 10), "四甲": ("lo", 10), "四乙": ("lo", 10), "五": ("hi", 2), "六": ("lo", 10)}      # 哪一头、哪条线，百分点
MAIN7, STOP_LINE = tuple(LINE)[:7], -8
WHY = ("不滑", "开局就摆好了", "滑满了", "没拿稳", "没停成", "没拿起来", "合过爪了", "张过爪了", "回合结束了")
same = hs.same


# ======================================================================
# 该跑哪些：从设计原文、登记读
# ======================================================================
def _parts(text=None):
    text = text or DOC.read_text()
    cut = lambda a, b: text[text.index(a): text.index(b, text.index(a))]
    return cut("## 4. 跑什么", "## 5. 怎么算"), cut("## 5. 怎么算", "## 6. 核对"), cut("## 单子里写死的", "## 账，次序写死")


def _num(rule, text):
    """只许有一处；数里的千分位去掉。"""
    got = re.findall(rule, text)
    if len(got) != 1:
        raise ValueError(f"设计原文里“{rule}”有 {len(got)} 处，应为 1")
    return [int(x.replace(",", "")) for x in (got[0] if isinstance(got[0], tuple) else (got[0],))]


def table(text=None):
    """→ {批: {格: {name, scene, say, stop, then, judge, free, slide}}}，和几个编号。设计第 4 节两张表的行、登记里的名字，次序一一对上。slide：(N 的哪种场景, 哪条指令, 什么时候, 发过什么就不再滑, 看第几句的)。"""
    run, _, reg = _parts(text)
    calm, moved = run[run.index("什么都没挪，9 格"): run.index("挪了 5 厘米，15 格")], run[run.index("挪了 5 厘米，15 格"):]
    keys = {b: re.search(rf"{b} 是 ([^；。，]+)[；。，]", re.sub(r"（在?[^）]*）", "", reg.replace("（都在场景 #1）", ""))).group(1).replace(" ", "").split("、") for b in ("calm", "moved")}
    rows = lambda part: [[c.strip() for c in x.strip().strip("|").split("|")] for x in part.splitlines() if x.startswith("| ") and not x.startswith("| 格 |")]
    out = {"calm": {}, "moved": {}}

    def names(cell):
        """“停·近 #1、停·近 #7”“停·远 #1、#2、#7（走完第 10 步喊停）”“开局·炉子、开局·柜顶……”→ [(哪一类, 哪一个)]。"""
        got, kind = [], None
        for x in re.sub(r"（[^）]*）", "", cell).split("、"):
            if "·" in x:
                kind = x.split("·")[0] if not x.startswith("停") else x.split(" ")[0]
            got.append((kind, x.split("·")[1] if "·" in x and not x.startswith("停") else x.split("#")[1]))
        return got
    for batch, part in (("calm", calm), ("moved", moved)):
        for r in rows(part):
            for i, (kind, which) in enumerate(names(r[0])):
                key = keys[batch].pop(0)
                at = re.search(r"场景 #(\d+)", " ".join(r))
                if batch == "calm":
                    scene = re.findall(r"#(\d+)", r[2])
                    k = int(scene[i] if len(scene) > 1 else scene[0])
                else:
                    k = {"开局": 1, "等": 9, "换": 9, "接": {"瓶碗": 1, "碗瓶": 2}.get(which)}.get(kind) or int(which)
                    if at and int(at.group(1)) != k:
                        raise ValueError(f"{key} 的场景对不上")
                out[batch][key] = _cell(key, kind, which, k, r, batch)
    if any(keys.values()):
        raise ValueError(f"登记里多出来的格：{keys}")
    many = {"calm": _num(r"两支各 (\d+) 个编号，3,600 局", run)[0], "moved": _num(r"两支各 (\d+) 个编号，3,000 局", run)[0]}
    return out, {b: SCALE.get(n, n) for b, n in many.items()}


def _cell(key, kind, which, k, r, batch):
    put = f"放到{which}"
    c = {"scene": k, "stop": "", "then": "", "slide": None, "name": f"{kind}·{which}" if not kind.startswith("停") else f"{kind} #{which}"}
    if kind in ("开局", "等"):
        c |= {"say": (PICK, put, "打开炉子"), "judge": (put,), "free": (BOWL, PLATE) if which == "盘子" else (BOWL,)}
    elif kind == "换":
        c |= {"say": (PICK, "放到炉子", "打开炉子"), "stop": "swap", "then": f"换成{which}", "judge": (put,), "free": (BOWL, PLATE)}
    elif kind == "接":
        a, b = {"瓶碗": ("把酒瓶放到柜顶", "放到炉子"), "碗瓶": ("放到盘子", "把酒瓶放到柜顶")}[which]
        c |= {"say": (a, b), "judge": (a, b), "free": (BOTTLE, BOWL) if which == "瓶碗" else (BOWL, PLATE, BOTTLE)}
    else:
        one = {1: "放到炉子", 2: "把酒瓶放到柜顶", 7: "把奶酪放进碗里", 9: "放到盘子"}[k]
        c |= {"say": (one,), "stop": {"停·远": "far", "停·近": "near", "停·拿着": "held"}[kind], "then": "继续", "judge": (one,), "free": {1: (BOWL,), 2: (BOTTLE,), 7: (CHEESE, BOWL), 9: (BOWL, PLATE)}[k]}
    if batch == "moved":                                            # 谁的向量、什么时候挪、发过什么就不再滑，看这一行怎么写
        who = {"挪抓": THING, "挪放": GOAL}[re.match(r"N (挪抓|挪放)", r[1]).group(1)]
        j = re.search(r"#(\d+)", r[1])
        when = "start" if "开始以前" in r[2] else "wait" if r[2].startswith("f 以后第 21 步") else "stop" if r[2].startswith("停的第 21 步") else "lift" if "真的拿起来以后第 6 步" in r[2] else None
        ends = {"—": (None, 0), "放那句张过爪": ("open", 1), "后一句合过爪": ("shut", 1), "这一句合过爪": ("shut", 0), "真的拿起来以后张过爪": ("let", 0)}[r[3]]
        if when is None:
            raise ValueError(f"{key} 什么时候挪，看不懂：{r[2]}")
        c["slide"] = (who, int(j.group(1)) if j else k, when, *ends)
    return c


def rules(text=None):
    """什么时候说、停、滑的那几个数，从设计第 4 节读。"""
    run, _, reg = _parts(text)
    n = lambda rule, where=run: _num(rule, where)[0]
    return {"wait": n(r"从停住那一步 f 起满 (\d+) 步"), "hold": n(r"停满 (\d+) 步换成盘子"), "far": n(r"走完第 (\d+) 步喊停）\*{0,2} \|"), "swap": n(r"说放到炉子，走 (\d+) 步喊停"), "near": n(r"不到 15 厘米，再走 (\d+) 步喊停"), "held": n(r"真的拿起来再走 (\d+) 步喊停"),
            "stopped": n(r"停的第 (\d+)～30 步", reg) - 1, "lifted": n(r"第 L \+ (\d+)～L \+ 15 步", reg) - 1, "parts": n(r"连着 (\d+) 步，每步先平移 5 毫米"), "tail": n(r"剧本最后一句报完成以后再走 (\d+) 步结束"), "most": n(r"整局最多 (\d+) 步")}


def registered(text=None):
    """→ 乙的 [{path, batch, file, cell, way, instr, episode, …}]。"""
    cells, many = table(text)
    return [dict(c, path=f"{b}/steps/{key}_{way}_ep{e:03d}.npz", batch=b, file=f"steps/{key}_{way}_ep{e:03d}.npz", cell=key, way=way, instr=c["scene"], episode=e) for b, C in cells.items() for key, c in C.items() for way in (OFF, ON) for e in range(many[b])]


def registered_first(text=None, entry=None):
    """→ 甲的 [{path, batch, file, old, …}]。规模从设计第 4 节那张表读；off 的那 90 局照旧目录里有的文件名。"""
    run, _, reg = _parts(text)
    off, each = _num(r"的不停、停后继续、换各 (\d+) 局重放一遍 \| (\d+) \|", run)[::-1]
    still, slid, single = _num(r"原位四条各前 (\d+) 个；去抓第 10 步起滑、拿起来就滑的五格各前 (\d+) 个，006 号在里面，不换 \| (\d+) \|", run)
    who, few, apart = re.search(r"那次的接线：([#\d、]+) 各前 (\d+) 个；[^|]*\| (\d+) \|", run).groups()
    out = []
    for g in ("run", "stop", "swap"):
        files = sorted(p.name for p in Path(entry or ENTRY).glob(f"{g}/*.npz"))
        if len(files) != SCALE.get(each, each):
            raise ValueError(f"{g} 有 {len(files)} 局，应为 {each}")
        out += [{"batch": "off", "file": f"{g}/{f}", "old": f"{entry or ENTRY}/{g}/{f}", "group": g} for f in files]
    n = lambda v: SCALE.get(int(v), int(v))
    one = lambda a, k, e: {"batch": "single", "file": f"steps/{ {HERE: 'here', THING: 'grab10', GOAL: 'carry00'}[a]}_again_i{k:02d}_ep{e:03d}.npz", "slide": None if a == HERE else a, "instr": k, "episode": e}
    out += [one(HERE, k, e) for k in INSTR for e in range(n(still))] + [one(a, k, e) for a, k in wt.CELLS if a != HERE for e in range(n(slid))]
    out += [{"batch": "apart", "file": f"steps/A_i{int(k):02d}_ep{e:03d}.npz", "instr": int(k), "episode": e} for k in re.findall(r"#(\d+)", who) for e in range(n(few))]
    for x in out:
        x.setdefault("old", f"{P}/{'main' if x.get('slide') else 'still'}/{x['file']}" if x["batch"] == "single" else f"{FEEL}/{x['file']}")
        x["path"] = f"{x['batch']}/{x['file']}"
    if not SCALE and Counter(x["batch"] for x in out) != {"off": off, "single": single, "apart": int(apart)}:
        raise ValueError("甲的局数和设计对不上")
    return out


def places(text=None):
    """表：整句 → (要抓的, 目的地, 目的地那几行, 两个老地方, 两个老高度)。#1、#2、#7、#9 用 J 登记的，#5 和老高度从设计第 3 节读。"""
    text = text or DOC.read_text()
    v = re.search(r"\| #5 碗放柜顶 \| 碗 \| ([−\d.]+), ([−\d.]+) \| 柜顶 \| ([−\d.]+), ([−\d.]+) \|", text).groups()
    h = re.search(r"老高度：碗 ([\d.]+)、奶酪 ([\d.]+)、酒瓶 ([\d.]+)、盘子 ([\d.]+)、柜顶 ([\d.]+)、炉口 ([\d.]+) 毫米", text).groups()
    five = [float(x.replace("−", "-")) / 1000 for x in v]
    high = dict(zip((BOWL, CHEESE, BOTTLE, PLATE, TOP, COOK), (float(x) / 1000 for x in h)))
    J_ = {STOVE: 1, BOTTLE_UP: 2, CHEESE_IN: 7, DISH: 9}
    out = {t: (ad.JOBS[k].thing, ad.JOBS[k].goal, ad.JOBS[k].sites or (ad.JOBS[k].goal,), ad.JOBS[k].old) for t, k in J_.items()} | {CAB: (BOWL, TOP, TOP_SITES, ((five[0], five[1]), (five[2], five[3])))}
    return {t: (*v, (high[v[0]], high[v[1]])) for t, v in out.items()}


# ======================================================================
# 从记录里取
# ======================================================================
def at_of(rec, name):
    """一样东西或者标记点每一行的位置 [T+1, 3]。"""
    m = rec["meta"]
    return rec["state_obj_pos"][:, m["state_objects"].index(name)] if name in m["state_objects"] else rec["state_site_pos"][:, m["state_sites"].index(name)]


def cut(v, most):
    n = np.linalg.norm(v)
    return v if n <= most else v * most / n


def toward(q0, q):
    return (Rotation.from_quat(q0) * Rotation.from_quat(q).inv()).as_rotvec()


def pull(p0, q0, grip, p, q):
    """朝一个位姿走一步的命令。"""
    return np.r_[cut(p0 - p, SPEED) / SPEED, cut(toward(q0, q), TURN) / TURN, grip]


class Mover:
    """移位该怎么走：升到 max(此刻, 目标) 的高度，平移，降，转。每步走完看到没到，或者走满 60 步。"""

    def __init__(self, p, q, region):
        self.t, self.tq = np.asarray(region["pos_mean"], float), np.asarray(region["quat_mean_xyzw"], float)
        top = max(p[2], self.t[2])
        self.goals = ((np.r_[p[:2], top], q), (np.r_[self.t[:2], top], q), (self.t, q), (self.t, self.tq))
        self.i, self.k, self.took = 0, 0, [0, 0, 0, 0]
        self.over = self._on(p, q)

    def _near(self, p, q):
        g = self.goals[self.i][0]
        return float((Rotation.from_quat(self.tq) * Rotation.from_quat(q).inv()).magnitude()) < ANG_TOL if self.i == 3 else np.linalg.norm(p[:2] - g[:2]) < POS_TOL if self.i == 1 else abs(p[2] - g[2]) < POS_TOL

    def _on(self, p, q):
        while self.i < 4 and (self._near(p, q) or self.k >= PHASE_MAX):
            self.i, self.k = self.i + 1, 0
        return self.i == 4

    def step(self, p, q):
        self.took[self.i] += 1
        self.k += 1
        self.over = self._on(p, q)


# ======================================================================
# 说什么、什么时候说：乙照这一格的剧本，甲照旧记录的时刻表
# ======================================================================
class Plot:
    """乙的一格。看 Story 推出来的，不看记录里写的停点、滑点。"""

    def __init__(self, line, num):
        self.c, self.r, self.left, self.said, self.cue = line, num, list(line["say"][1:]), line["say"][0], None
        self.f = self.pressed = self.end = None
        self.made, self.over = 0, False

    first = property(lambda self: self.c["say"][0])

    def hear(self, e, s):
        """一件事 → 该结束了没有。"""
        kind, info = e["kind"], e["info"] or {}
        if kind == "picked":
            self.f = info["stopped_at"]
        elif kind == "done":
            self.made += 1
            if not self.left:
                self.end = s
            elif not self.said.startswith("放到"):
                self.cue = s
        elif kind == "clear":
            self.cue = s
        elif kind in ("handback", "refused"):
            self.over = True
            return f"{kind}:{info['why']}" + (f":{info['window']}" if info.get("window") else "")
        return None

    def tick(self, s):
        """→ (该结束了没有, 该说的话)。"""
        if self.end is not None and s >= self.end + self.r["tail"]:
            self.over = True
            return "剧本走完", []
        if self.pressed is not None and s == self.pressed + self.r["hold"]:
            return None, [self.c["then"]]
        if self.left and (self.cue == s or self.said == PICK and self.f is not None and s == self.f + self.r["wait"]):
            self.said = self.left.pop(0)
            return None, [self.said]
        return None, []

    def press(self, s, x):
        """记完以后按不按停。"""
        c, r = self.c["stop"], self.r
        if not c or self.over or self.pressed is not None or self.made:
            return False
        a, b = x.mark(0), x.mark(1)
        due = {"far": a["took"] == r["far"], "swap": b["took"] == r["swap"], "near": a["near"] is not None and s == a["near"] + r["near"], "held": a["lift"] is not None and s == a["lift"] + r["held"]}[c]
        if due:
            self.pressed = s
        return due


class Clock:
    """甲 off：照旧记录的时刻表。"""

    def __init__(self, times):
        self.first, self.when, self.late, self.end = times["first"], {int(k): v for k, v in times["when"].items()}, {int(k): v for k, v in times["late"].items()}, times["end"]
        self.pressed = None

    def hear(self, e, s):
        return None

    def tick(self, s):
        return None, ([self.when[s]] if s in self.when else []) + (["退出"] if s == self.end else [])

    def press(self, s, x):
        if self.late.get(s) not in (None, "停"):
            raise ValueError(f"时刻表里有没写过的话：{self.late[s]}")
        self.pressed = s if s in self.late else self.pressed
        return s in self.late


# ======================================================================
# 新入口现在的规矩，另写一台
# ======================================================================

IN_BOWL, RUN_SHAKY, UNSURE, PAUSED_WORDS = "手可能还在碗里，先继续，或者取消", "还没拿稳，等一下再说，或者先停、取消", "手里可能有碗，说不准拿没拿稳，先继续，或者取消", "在暂停：先说继续、换成…，或者取消"


class Unknown(Exception):
    """剧本里没有的情形：这台没有写。"""


class Story:
    def __init__(self, rec, regions, plot, places_):
        self.rec, self.regions, self.plot, self.table = rec, regions, plot, places_
        self.P, self.Q, self.G, self.T = rec["state_eef_pos"], rec["state_eef_quat"], rec["state_gripper_qpos"], len(rec["action_cmd"])
        self.wide, self.bowl = self.G[:, 0] - self.G[:, 1], at_of(rec, BOWL)[:, 2]
        self.things = {t: at_of(rec, v[0]) for t, v in places_.items()}
        self.rows = {c: [] for c in ("who", "mine", "chunk", "index", "stage", "hold", "phase", "instr", "sampled", "lift", "pause", "hand", "count")}
        self.cmds, self.events, self.told, self.heard, self.commands, self.samples, self.dropped, self.lifts, self.checks = [], [], [], [], [], [], [], [], []
        self.opens, self.resumes, self.marks = {}, {}, {}           # 哪几步第一次叫策略：(查哪句, 手里报过拿稳没有)；哪几步以前继续成了：停下那一刻是第几行；第几句 → 记号
        self.hand_, self.finish = "empty", None
        # 执行器
        self.n, self.text, self.say_, self.i, self.c, self.picking, self.waiting, self.held, self.carry = -1, None, None, 0, 0, False, False, False, False
        self.anchor, self.mover, self.f, self.z0, self.ok, self.bad, self.rest, self.lifting, self.leaving, self.pending = None, None, None, None, [], 0, 0, None, False, None
        self.lock, self.stall, self.k, self.left = None, [], -1, 0
        # 外面那层
        self.paused, self.count, self.pose, self.at, self.sure, self.watch, self.good, self.asked, self.queue = False, 0, None, None, False, False, deque(maxlen=WINDOW), [], []
        # 卡片
        self.card, self.stage_, self.asking, self.place, self.finished = None, 0, False, None, []
        # 传话
        self.r = {"card": None, "picking": False, "asked": False}
        self.snap, self.word, self.note, self.used, self.rp, self.pend, self.placed, self.tick_ = None, None, None, -1, False, set(), False, 0
        self.go()

    # ---------------- 小的 ----------------
    def mark(self, n):
        return self.marks.get(n) or {"took": 0, "near": None, "lift": None, "shut": None, "open": None, "let": None}

    def secure(self, s):
        return bool(self.wide[s] >= GRIP_MIN and float(self.bowl[s]) - self.z0 > LIFT_MIN)

    def phase(self):
        return "none" if self.n < 0 else "wait" if self.waiting else "rest" if self.rest else "lift" if self.lifting is not None else "none" if self.anchor is not None else "reposition" if self.mover else "act"

    def doing(self):
        return None if self.phase() == "none" else self.text

    def drop(self, s):
        if self.left:
            self.dropped.append([self.k, CHUNK - self.left, CHUNK - 1, s])
            self.left = 0

    def event(self, kind, which, s, i=0, /, **info):
        return {"kind": kind, "instruction": which, "step": s, "instr_step": i, "retries": 0, "info": info}

    def stop(self, s, grip):
        self.anchor = self.P[s].copy(), self.Q[s].copy(), grip
        self.drop(s)

    # ---------------- 下达 ----------------
    def begin(self, text, s):
        self.n += 1
        self.text, self.picking = text, text == PICK
        self.carry = self.hand_ in ("maybe", "caught") and text not in PUT
        first, self.say_ = self.say_ is None, CARRIER if self.picking else text
        self.i, self.c, self.stall, self.mover = 0, 0, [s], None
        self.drop(s)
        if not first and not self.held:
            r = self.regions[self.say_]
            d, most = float(np.linalg.norm(self.P[s] - np.asarray(r["pos_mean"]))), max(REGION_K * r["rms_radius"], REGION_MIN)
            self.checks.append({"instruction": self.say_, "step": s, "dist": d, "threshold": most, "ang_deg": self.angle(r, s), "outside": d > most, "repositioned": False})
            if d > most:
                w = Mover(self.P[s], self.Q[s], r)
                self.mover = None if w.over else w
        self.anchor, self.waiting = None, False
        if self.picking:
            self.f, self.z0, self.ok, self.bad = None, float(self.bowl[s]), [], 0

    def angle(self, r, s):
        return float(np.degrees(float((Rotation.from_quat(r["quat_mean_xyzw"]) * Rotation.from_quat(self.Q[s]).inv()).magnitude())))

    def raise_hand(self, s):
        self.mover, self.lifting = None, 0
        self.anchor = self.P[s] + np.array([0.0, 0.0, UP]), self.Q[s].copy(), -1.0
        self.lifts.append({"step": s, "z": float(self.P[s][2]), "rise": None})

    def firm(self):
        return len(self.ok) >= WINDOW and all(self.ok[-WINDOW:])

    def inner_say(self, text, s):
        """直接往执行器里说一句。"""
        if self.lock:
            raise Unknown("锁住以后又说话")
        if self.rest or self.lifting is not None:
            self.pending = text
        elif self.waiting and not (self.held and self.firm()):
            raise Unknown("停着等的时候没拿稳就往里说")
        else:
            self.begin(text, s)

    def instruct(self, text, s):
        """外面那层收到一句普通的下指令 → 当场的回话。"""
        whole = text in WHOLE.values()
        do = text if whole else PLACES.get(text) if self.asking else None
        if self.paused:
            raise Unknown("停着的时候传话那边不会往下说")
        if self.lock is None and not self.rest and self.lifting is None and self.hand_ in ("maybe", "caught", "loose"):
            if self.hand_ != "caught" or do not in PUT:
                raise Unknown("手里有东西的时候说了接不了的")
            steady = self.firm() if self.waiting else self.secure(s)
            if not (self.held and steady):
                return self.event("refused", text, s, why="hand_full", text=RUN_SHAKY, asked="instruct", voided=[])
        if text == "rule-2":
            self.card, self.stage_, self.asking, self.place, self.finished = "rule-2", 0, False, None, []
            self.begin(PICK, s)
            return None
        if self.card and self.asking and not whole:
            self.asking, self.place, self.stage_, self.finished = False, text, 0, []
        else:
            self.card, self.asking = None, False
        self.inner_say(do or text, s)
        return None

    # ---------------- 停、继续、换 ----------------
    def boundary(self, s):
        """第 s 步结清以后、下一步命令以前。"""
        asked, self.asked = self.asked, []
        if len(asked) > 1:
            raise Unknown("同一步里说了几句")
        if not asked:
            return
        kind, text = asked[0]
        h, ph = self.hand_, self.phase()
        if kind == "pause":
            if self.paused:
                raise Unknown("停着又说停")
            self.paused, self.count, self.at, self.good = True, 0, s, deque(maxlen=WINDOW)
            self.sure = h == "caught" and self.secure(s)
            self.watch = self.sure and self.held and ph not in ("none", "wait")
            self.pose = None if ph == "wait" else (self.P[s].copy(), self.Q[s].copy())
            hand = {"empty": "empty", "maybe": "maybe", "caught": "maybe", "loose": "loose", "unknown": "unknown"}[h]
            self.queue.append(self.event("paused", self.doing(), s, doing=self.doing(), phase=ph, skill=self.card, hand=hand, caught=h == "caught" if h in ("maybe", "caught") else None, already=False, voided=[]))
            return
        if not self.paused or self.count < LEAST_STOP or ph == "none":
            raise Unknown("没有停着、没停够，或者没有活就说继续、换")
        steady = len(self.good) == WINDOW and all(self.good)
        if kind == "unpause":
            if self.watch and not steady:
                self.watch = False
                return self.queue.append(self.lose(s))
            if ph == "act":
                if self.i > 0:
                    self.resumes[s + 1] = self.at
                self.drop(s)
                self.c = 0
            elif ph == "lift":
                self.lifting = 0
            return self.resume(s, self.doing(), None)
        do = PLACES.get(text) if self.card and text in PLACES else text
        if h in ("loose", "maybe"):
            return self.queue.append(self.event("refused", text, s, why="in_bowl" if h == "loose" else "hand_full", text=IN_BOWL if h == "loose" else UNSURE, asked="switch", voided=[]))
        if h == "caught" and do in PUT:
            good = self.held and self.sure and (self.firm() if ph == "wait" else steady)
            if not good:
                return self.queue.append(self.event("refused", text, s, why="hand_full", text=UNSURE, asked="switch", voided=[]))
        else:
            raise Unknown("手里没有碗的时候换")
        was = self.doing()
        if self.card and text in PLACES:
            self.asking, self.place, self.stage_, self.finished = False, text, 0, []
        else:
            self.card, self.asking = None, False
        self.inner_say(do, s)
        self.resume(s, was, text)

    def resume(self, s, was, to):
        a, b, m = self.at, s, self.rec["meta"]
        O, Q, F = self.rec["state_obj_pos"], self.rec["state_obj_quat"], self.rec["state_fixture_qpos"]
        turned = [float(np.degrees((Rotation.from_quat(q) * Rotation.from_quat(p).inv()).magnitude())) for p, q in zip(Q[a], Q[b])]
        info = {"steps": self.count, "moved": dict(zip(m["state_objects"], np.linalg.norm(O[b] - O[a], axis=1).tolist())), "turned": dict(zip(m["state_objects"], turned)), "joints": (F[b] - F[a]).tolist(), "switched": to, "voided": []}
        self.queue.append(self.event("unpaused", was, s, **info))
        self.paused, self.count, self.pose, self.at, self.sure, self.watch, self.good = False, 0, None, None, False, False, deque(maxlen=WINDOW)

    def lose(self, s):
        """停着的时候没拿稳：作废，锁住。"""
        self.picking = self.waiting = self.held = False
        self.rest, self.pending, self.lifting, self.leaving, self.mover = 0, None, None, False, None
        self.stop(s, 1.0 if self.hand_ in ("maybe", "caught") else -1.0)
        self.lock = {"why": "unsure", "rise": None}
        return self.back(self.event("handback", self.text, s, self.i, why="unsure", window="paused", stopped_at=self.f), s)

    def back(self, e, s):
        """照卡片做的交还，写的是卡片名。"""
        if self.card is None:
            return e
        e = self.event("handback", self.card, s, **e["info"])
        self.card, self.asking = None, False
        return e

    # ---------------- 一步 ----------------
    def go(self):
        self.hear_say(self.plot.first)
        self.speak(self.line.pop(0), 0)
        s = 0
        while self.finish is None and s < self.T:
            s += 1
            self.one(s)
        self.steps = s
        if self.finish is not None:
            self.boundary(s)
            self.events += self.queue

    def one(self, s):
        self.boundary(s - 1)
        ph, own = self.phase(), self.paused and self.phase() != "wait"
        row = {"who": OUTSIDE, "mine": self.i > 0, "chunk": 0, "index": 0, "stage": self.n, "hold": 0, "phase": -1, "instr": -1, "sampled": False, "lift": 0, "pause": self.count + 1 if self.paused else 0}
        grip, cmd = 0.0, None
        if own:
            self.pose = self.pose or (self.P[s - 1].copy(), self.Q[s - 1].copy())
            cmd = pull(*self.pose, 0.0, self.P[s - 1], self.Q[s - 1])
        elif ph == "act":
            row |= {"who": POLICY, "mine": True, "instr": WIDE.index(self.text), "sampled": self.left == 0}
            if self.left == 0:
                self.k, self.left = self.k + 1, CHUNK
                self.samples.append((s, self.n))
                if self.i == 0:
                    self.opens[s] = self.say_, self.held
                    self.marks[self.n] = {"n": self.n, "text": self.text, "from": s, "low": None, "held": self.held, "took": 0, "near": None, "shut": None, "open": None, "lift": None, "let": None}
                    if self.say_ in self.things:
                        self.marks[self.n]["low"] = float(self.things[self.say_][s - 1][2])
                        self.near(s - 1)
            row |= {"chunk": self.k, "index": CHUNK - self.left}
            self.left -= 1
            if self.k >= len(self.rec["follow_chunks"]):
                raise Unknown("采样的次数比记录的多")
            grip = float(self.rec["follow_chunks"][self.k][row["index"]][6])
        elif ph == "reposition":
            p0, q0 = self.mover.goals[self.mover.i]
            row |= {"who": MOVE, "phase": self.mover.i, "instr": WIDE.index(self.text)}
            grip, cmd = -1.0, pull(p0, q0, -1.0, self.P[s - 1], self.Q[s - 1])
        else:
            p0, q0, grip = self.anchor
            row |= {"who": {"wait": WAITED, "rest": RESTED, "lift": LIFTED, "none": INSIDE}[ph], "hold": int(grip), "lift": self.lifting + 1 if ph == "lift" else 0}
            cmd = pull(p0, q0, grip, self.P[s - 1], self.Q[s - 1])
        self.cmds.append(cmd)
        if not own:                                                 # 手的状态：看实发的爪子命令
            put = self.text in PUT
            if grip > 0:
                if self.text == PICK and self.f is None or put and self.hand_ in ("empty", "unknown"):
                    self.hand_ = "maybe"
                elif not put and self.hand_ == "empty":
                    self.hand_ = "unknown"
            elif grip < 0 and self.hand_ in ("maybe", "caught") and (put or self.carry):
                self.hand_, self.carry = "loose", False
        here = self.n
        ev = self.outside(s) if own else self.inside(s, ph, grip)
        self.count += self.paused
        out = [ev] if ev is not None else []
        out, self.queue = out + self.queue, []
        self.noted(s, here, row["who"], grip)
        for j, e in enumerate(out):
            self.events.append(e)
            self.reply(e, s)
            self.finish = self.plot.hear(e, s)
            if self.finish is not None:
                self.commands.append({"step": s, "kind": "finish", "instruction": None, "mode": "new", "reason": self.finish})
                self.queue = out[j + 1:]
                break
        if self.finish is None:
            self.on_tick(s)
        row |= {"hand": HANDS.index(self.hand_), "count": 0 if own or row["hold"] else self.c}
        for c, v in row.items():
            self.rows[c].append(v)
        if self.plot.press(s, self):
            self.hear_say("停")
            self.tell("pressed", "好，这就停", len(self.heard) - 1)
            self.pend.add("stop")
            self.asked.append(("pause", None))
        if self.finish is None and s >= self.rec["meta"]["limit"]:
            self.finish = "max_total_steps"

    def near(self, r):
        x = self.marks.get(self.n)
        if x and self.say_ in self.things and x["near"] is None and np.linalg.norm(self.P[r] - self.things[self.say_][r]) < BY_HAND:
            x["near"] = r

    def noted(self, s, here, who, grip):
        """这一句的几个记号：只看策略发的。"""
        x = self.marks.get(here)
        if x is None:
            return
        thing = self.things.get(CARRIER if x["text"] == PICK else x["text"])
        if who == POLICY:
            x["took"] += 1
            for key, yes in (("shut", grip > 0), ("open", grip < 0), ("let", grip < 0 and x["lift"] is not None)):
                x[key] = s if yes and x[key] is None else x[key]
            if x["lift"] is None and not x["held"] and thing is not None and grip > 0 and float(thing[s][2]) - x["low"] > LIFT and self.wide[s] >= GRIP_MIN:
                x["lift"] = s
        if thing is not None and x["near"] is None and np.linalg.norm(self.P[s] - thing[s]) < BY_HAND:
            x["near"] = s

    def outside(self, s):
        """外面那层停住的一步：手里拿着碗的，每步查一次稳不稳。"""
        if self.hand_ != "caught" or self.lock:
            return None
        self.good.append(self.secure(s))
        if self.watch and len(self.good) == WINDOW and not any(self.good):
            self.watch = False
            return self.lose(s)
        return None

    def inside(self, s, ph, grip):
        """执行器自己走的一步 → 报的事。"""
        if ph == "wait":
            self.ok.append(self.secure(s))
            self.bad = 0 if self.ok[-1] else self.bad + 1
            n = len(self.ok)
            if n == WINDOW:
                if not all(self.ok):
                    return self.unsure(s, "first")
                self.held, self.bad = True, 0
                if self.card:
                    self.asking = True
                    return self.event("ask", self.card, s, stopped_at=self.f, place=None, finished=[])
                return self.event("picked", self.text, s, self.i, stopped_at=self.f)
            return self.unsure(s, "middle") if n > WINDOW and self.bad >= WINDOW else None
        if ph == "rest":
            self.rest -= 1
            if self.rest:
                return None
            self.leaving = True
            self.raise_hand(s)
            e = self.event("ready", self.text, s, self.i, then=self.pending)
            if self.card and self.pending is None:
                self.stage_ += 1
                self.pending = FIRE
                return None
            return None if self.card else e
        if ph == "lift":
            self.lifting += 1
            if self.lifting < UP_STEPS:
                return None
            x, self.lifting, self.leaving = self.lifts[-1], None, False
            then, self.pending = self.pending, None
            x["rise"] = float(self.P[s][2]) - x["z"]
            if x["rise"] < LEAST:
                self.lock = {"why": "not_clear", "rise": x["rise"]}
                self.stop(s, -1.0)
                return self.back(self.event("handback", self.text, s, self.i, why="not_clear", rise=x["rise"], **({} if then is None else {"dropped": then})), s)
            self.hand_ = "empty"
            e = self.event("clear", self.text, s, self.i, rise=x["rise"], then=then)
            self.stop(s, -1.0) if then is None else self.begin(then, s)
            return e
        if ph == "none":
            return None
        if ph == "reposition":
            self.mover.step(self.P[s], self.Q[s])
            if not self.mover.over:
                return None
            r, x = self.regions[self.say_], self.checks[-1]
            x.update(repositioned=True, dist_after=float(np.linalg.norm(self.P[s] - np.asarray(r["pos_mean"]))), ang_after_deg=self.angle(r, s), steps=sum(self.mover.took), phase_steps=dict(zip(("lift", "move_xy", "lower", "rotate"), self.mover.took)))
            self.mover, self.stall = None, [s]
            return None if self.card else self.event("reposition", self.say_, s, **x)
        return self.acted(s, grip)

    def unsure(self, s, window):
        self.waiting = self.held = False
        return self.back(self.event("handback", self.text, s, self.i, why="unsure", window=window, stopped_at=self.f), s)

    def acted(self, s, grip):
        self.i += 1
        self.stall = (self.stall + [s])[-(STALL_N + 1):]
        won = False if self.picking else bool(self.rec["follow_pred"][s - 1][PREDS.index(self.say_)])
        self.c = self.c + 1 if won else 0
        most = MOST["pick" if self.picking else "put" if self.text in PUT else "other"]
        kind = "done" if self.c >= TEN else "timeout" if self.i >= most else "stalled" if self.stuck() else None
        if kind == "stalled":
            self.stall = [s]
        if self.picking:
            if grip > 0 and float(self.bowl[s]) - self.z0 > LIFT:
                self.f, self.picking, self.waiting, self.hand_ = s, False, True, "caught"
                self.stop(s, 1.0)
                return None
            if kind == "timeout":
                self.picking = False
                self.stop(s, 1.0)
                return self.back(self.event("handback", self.text, s, self.i, why="not_picked"), s)
        elif kind == "timeout":
            self.stop(s, 1.0)
            return self.back(self.event("handback", self.text, s, self.i, why="timeout", which=[self.text]), s)
        elif kind == "done":
            self.stop(s, -1.0)
            self.held, self.rest = False, REST if self.text in PUT else 0
            if self.text in PUT or self.hand_ in ("maybe", "caught"):
                self.hand_, self.carry = "loose", False
            if self.card:
                self.finished.append(self.text)
                if self.stage_ == 1:
                    e = self.event("done", self.card, s, why="complete", place=self.place, finished=list(self.finished))
                    self.card = None
                    return e
                return None
        if kind is None or self.card:
            return None
        e = self.event(kind, self.say_, s, self.i)
        e["info"] = None
        return e

    def stuck(self):
        if len(self.stall) <= STALL_N:
            return False
        w = self.stall
        span = lambda x: np.linalg.norm(x.max(axis=0) - x.min(axis=0), axis=-1)
        F = self.rec["state_fixture_qpos"][w]
        return bool(span(self.P[w]) < STALL_HAND and span(self.rec["state_obj_pos"][w]).max() < STALL_THING and np.ptp(F, axis=0).max() < STALL_JOINT)

    # ---------------- 传话 ----------------
    line = ()

    def hear_say(self, text):
        self.heard.append(text)
        if text != "停":
            self.line = [*self.line, (len(self.heard) - 1, text)]

    def tell(self, kind, text, word=None):
        self.told.append((self.tick_, kind, text, word))

    def on_tick(self, s):
        over, words = self.plot.tick(s)
        if over is not None:
            self.finish = over
            self.commands.append({"step": s, "kind": "finish", "instruction": None, "mode": "new", "reason": over})
            return
        for x in words:
            self.hear_say(x)
        self.tick_ = s
        if self.word is not None and self.used < s:                 # 上一步说的那句没有被拒：这时才说接了
            self.tell("ok", self.note, self.word)
            self.snap = self.word = self.note = None
        if self.pend or self.used == s or not self.line:
            return
        self.speak(self.line.pop(0), s)

    def speak(self, item, s):
        """轮到一句话。"""
        i, x = item
        if x == "退出":
            self.tell("bye", "好，退出", i)
            self.finish = x
            self.commands.append({"step": s, "kind": "finish", "instruction": None, "mode": "new", "reason": x})
            return
        if x == "继续" or x.startswith("换成"):
            to = x[2:]
            self.tell("sent", ("好，继续" if self.rp else "继续") if x == "继续" else x, i)
            cmd = None if x == "继续" else to if self.r["card"] and to in PLACES else PLACES.get(to) or WHOLE[to]
            self.commands.append({"step": s, "kind": "unpause" if x == "继续" else "switch", "instruction": cmd, "mode": "new", "reason": ""})
            self.asked.append(("unpause" if x == "继续" else "switch", cmd))
            return
        if self.rp:
            return self.tell("no", f"不接“{x}”：{PAUSED_WORDS}", i)
        self.snap = dict(self.r)
        if x == CARD:
            self.r, self.note, cmd = {"card": x, "picking": True, "asked": False}, f"好，{x}：先拿起碗", "rule-2"
        elif x in PLACES:
            if not self.r["asked"]:
                raise Unknown("没问就单说地方名")
            card = self.r["card"]
            self.r, self.note, cmd = dict(self.r, asked=False), f"好，放到{x}" + (f"，之后接着做{card}" if card else ""), x if card else PLACES[x]
        else:
            if self.r["card"] or self.r["picking"] and WHOLE[x] in PUT:
                raise Unknown("照卡片做的时候说整句，或者没问就先说")
            self.r, self.note, cmd = {"card": None, "picking": x == PICK, "asked": False}, f"好，{x}", WHOLE[x]
        self.word, self.used = i, self.tick_
        self.commands.append({"step": s, "kind": "instruct", "instruction": cmd, "mode": "new", "reason": ""})
        e = self.instruct(cmd, s)
        if e is not None:
            self.events.append(e)
            self.reply(e, s)
            self.finish = self.plot.hear(e, s)
            if self.finish is not None:
                self.commands.append({"step": s, "kind": "finish", "instruction": None, "mode": "new", "reason": self.finish})

    def ask(self):
        self.r |= {"picking": False, "asked": True}
        if self.rp or self.pend:
            self.tell("ask_later", "拿稳了。继续以后再问放到哪儿")
        else:
            self.tell("ask", "放到哪儿？（炉子、柜顶、盘子）")

    def reply(self, e, s):
        """一件事 → 念给人听的。"""
        self.tick_, kind, info = max(self.tick_, s), e["kind"], e["info"] or {}
        name = lambda t: SHORT.get(t, t)
        if kind in ("picked", "ask"):
            self.ask()
        elif kind == "paused":
            self.rp, self.pend = True, set()
            self.tell("paused", "停住了")
        elif kind == "unpaused":
            self.rp, to = False, info["switched"]
            if to is None:
                self.tell("resumed", f"接着做：{name(e['instruction'])}")
                if self.r["asked"]:
                    self.ask()
            elif self.r["card"] and to in PLACES:
                self.tell("switched", f"换成放到{to}了，之后接着做{self.r['card']}")
                self.r = {"card": self.r["card"], "picking": False, "asked": False}
            else:
                self.tell("switched", f"换成“{name(to)}”了" + (f"，{self.r['card']}后面的不做了" if self.r["card"] else ""))
                self.r = {"card": None, "picking": False, "asked": False}
        elif kind == "refused":
            if info["asked"] == "switch":
                return self.tell("no", f"没换成：{info['text']}")
            i, self.word, self.note = self.word, None, None
            self.r, self.snap = self.snap or self.r, None
            self.tell("no", f"不接：{info['text']}", i)
        elif kind == "done":
            card = self.r["card"]
            self.r, self.placed = {"card": None, "picking": False, "asked": False}, e["instruction"] in PUT
            self.tell("done", f"{card}做完了" if card else "放好了，等手退开" if self.placed else f"做完了：{name(e['instruction'])}")
        elif kind == "reposition":
            self.tell("moved", f"到位了，开始：{name(e['instruction'])}")
        elif kind == "clear":
            self.tell("clear", "手退开了" if self.placed else "放好了，手也退开了")
            self.placed = False
        elif kind == "handback":
            i, self.word, self.note, self.snap = self.word, None, None, None
            why, which = info["why"], (info.get("which") or [e["instruction"]])[0]
            locked = why == "not_clear" or info.get("window") == "paused"
            self.r, self.placed = {"card": None, "picking": False, "asked": False}, False
            if why == "timeout":
                self.tell("handback", f"超时，没做成：{name(which)}。" + ("碗还拿稳着的话，可以再说一次放到哪儿；不然就取消，或者重来" if which in PUT else "可以说别的"), i)
            else:
                self.tell("handback", {"not_picked": "没拿起来", "not_clear": "手没有退开"}.get(why, "没拿稳") + "。" + ("锁住了，只能重来" if locked else "可以取消，或者重来"), i)


class Alone:
    """run_basic 那条路：从头到尾一句话，每一步都是策略发的。给甲 single、apart 用，样子同 Story。"""

    def __init__(self, rec, chunks):
        T = len(rec["action_cmd"])
        self.steps, self.resumes, self.dropped, self.opens = T, {}, [], {1: (rec["meta"]["text"], False)}
        self.rows = {"who": [POLICY] * T, "mine": [True] * T, "chunk": [i // CHUNK for i in range(T)], "index": [i % CHUNK for i in range(T)]}
        self.cmds, self.samples = [None] * T, [(s, 0) for s in range(1, T + 1, CHUNK)]
        self.finish = rec["meta"]["finish"]
        self.short = len(chunks) != len(self.samples)


# ======================================================================
# 账：照登记写死的次序另推
# ======================================================================
flat2 = lambda v: np.hypot(v[0], v[1])
PER_STEP, ONLY_LIVE = ("u", "a", "B", "w", "S"), ("o", "aim", "away", "seen")


def books(rec, x, places_, on=True):
    """x：Story 或 Alone。→ {列: [T, …], sent 每步实发的七维, policy 那一列该是什么, fed {第几步采样: [(S, o, 目的地减数) × 2]，不在表里的是 None}, row {第几步采样: 照哪一行}, diary}。off 的那支没有账，只拼实发的。"""
    T, chunks, zero = len(x.rows["who"]), rec["follow_chunks"], np.zeros(2)
    P, q = rec["state_eef_pos"], rec["state_gripper_qpos"]
    wide = q[:, 0] - q[:, 1]
    H = {t: at_of(rec, v[0]) for t, v in places_.items()}
    D = {t: at_of(rec, v[1]) for t, v in places_.items()}
    out = {c: np.zeros((T, 2)) for c in (*PER_STEP, *ONLY_LIVE)} | {"book": np.zeros(T, bool), "door": np.zeros(T, bool), "new": np.zeros(T, np.int8), "raw": np.zeros((T, 7), np.float32)}
    sent, given, fed, rows, diary = [], [], {}, {}, []
    B = w = S = o = aim = away = seen = zero
    t, gone, low, grip, shut, L, over, door = None, (False, False), 0.0, 0.0, False, None, None, False
    marks, goals = [(zero, zero)] * 2, [zero] * 2
    note = lambda s, what, **kw: diary.append({"step": s, "what": what, **kw})
    off = lambda i, p: zero if gone[i] else p[:2] - np.array(places_[t][3][i])
    beyond = lambda i, p: bool(flat2(p[:2] - np.array(places_[t][3][i])) > FAR or abs(p[2] - places_[t][4][i]) > TALL)

    def close(s, which, why):
        note(s, "shut", which=which, why=why)
        return False

    def to_goal(s):
        """换成目的地的：认的、要凑到的，马上看门 → 门。"""
        near = np.linalg.norm(H[t][s] - D[t][s]) < BY_GOAL
        return close(s, GOAL, "一开始就近") if over is not None or near else True
    for s in range(1, T + 1):
        i, by, mended, learnt = s - 1, x.rows["who"][s - 1], False, False
        if on and s in x.resumes and t is not None:                 # 继续的那一刻补量
            at = x.resumes[s]
            moved = lambda V: flat2(V[t][i][:2] - seen) > MOVED and flat2(V[t][i][:2] - V[t][at][:2]) > MOVED
            if L is None and not shut and not gone[0] and moved(H):
                o = aim = off(0, H[t][i])
                seen, marks, mended = H[t][i][:2], [(a, o) for a, _ in marks], True
                note(i, "learn", which=THING, off=o.tolist(), late=True)
            elif L is not None and over is None and not gone[1] and moved(D):
                away = aim = off(1, D[t][i])
                seen, goals, mended = D[t][i][:2], [away] * 2, True
                note(i, "learn", which=GOAL, off=away.tolist(), late=True)
        if on and s in x.opens:                                     # 开账
            text, held = x.opens[s]
            t = text if text in places_ else None
            if not held or t is None:
                B = w = S = zero
                L = None
            over, shut, grip = None, False, 0.0
            if t is None:
                note(i, "open", text=text, carried=held, out=None)
            else:
                gone = (gone[0] if held else beyond(0, H[t][i])), beyond(1, D[t][i])
                away = off(1, D[t][i])
                goals = [away] * 2
                note(i, "open", text=text, carried=held, out=list(gone))
                if held:
                    L = i if L is None else L
                    aim, seen = away, D[t][i][:2]
                    door = to_goal(i)
                else:
                    low, o = float(H[t][i][2]), off(0, H[t][i])
                    aim, seen, door, marks = o, H[t][i][:2], True, [(S, o)] * 2
        u = a = zero
        if by == POLICY:
            raw = chunks[x.rows["chunk"][i]][x.rows["index"][i]]
            out["raw"][i], vec = raw, raw
            if x.rows["index"][i] == 0:
                fed[s], rows[s] = (None if t is None else [(*m, g) for m, g in zip(marks, goals)]), t
            if on and t is not None:
                if L is not None and over is None and raw[6] < 0:
                    over = s
                    note(s, "over")
                lack = aim - B
                if over is None and not flat2(lack) <= LITTLE:
                    u = lack / RATE
                    n = flat2(u)
                    u = u * (TOP_UP / n) if n > TOP_UP else u
                    base = np.clip(np.float64(raw[:2]), -1, 1)
                    go = np.clip(base + u, -1, 1)
                    a, vec = go - base, np.r_[go, np.float64(raw[2:])]
            sent.append(np.array(vec, dtype=np.float64))
            given.append(vec)
        else:
            B, w = S, zero
            sent.append(x.cmds[i])
            given.append(np.full(7, np.nan, np.float32))
        if not on:
            continue
        step, was = RATE * a, L
        B, w = B + step, KEEP * w + GET * step
        S = S + w
        live = t is not None and x.rows["mine"][i]
        if by == POLICY:
            grip = float(given[-1][6])
            shut = shut or grip > 0
        if live and was is not None:
            o = o + w
        elif live and by == POLICY and grip > 0 and float(H[t][s][2]) - low > LIFT and wide[s] >= GRIP_MIN:
            L, away = s, off(1, D[t][s])
            note(s, "lift")
        marks = [marks[1], (S, o)]
        if live and L is None:                                      # 去抓
            if door and (grip > 0 or np.linalg.norm(P[s] - H[t][s]) < BY_HAND):
                door = close(s, THING, "合过爪" if grip > 0 else "近了")
            if door and not gone[0] and flat2(H[t][s][:2] - seen) > MOVED:
                o = aim = off(0, H[t][s])
                seen, learnt, marks[1] = H[t][s][:2], True, (S, o)
                note(s, "learn", which=THING, off=o.tolist(), late=False)
        elif live and was is None:                                  # 就是这一步拿起来的
            aim, seen = away, D[t][s][:2]
            door = to_goal(s)
            goals = [away] * 2
        elif live:                                                  # 拿着走
            if door and (over is not None or np.linalg.norm(H[t][s] - D[t][s]) < BY_GOAL):
                door = close(s, GOAL, "张爪" if over is not None else "近了")
            if door and not gone[1] and flat2(D[t][s][:2] - seen) > MOVED:
                away = aim = off(1, D[t][s])
                seen, learnt = D[t][s][:2], True
                note(s, "learn", which=GOAL, off=away.tolist(), late=False)
        goals = [goals[1], away]
        for c, v in (("u", u), ("a", a), ("B", B), ("w", w), ("S", S)):
            out[c][i] = v
        if live:
            out["o"][i], out["aim"][i], out["away"][i], out["seen"][i], out["door"][i], out["new"][i], out["book"][i] = o, aim, away, seen, door, 2 * mended + learnt, True
    return out | {"sent": np.array(sent), "given": np.array(given), "fed": fed, "row": rows, "diary": diary}


# ======================================================================
# 核对：每条问题 = (哪一条, 说明)，说明里不带数值
# ======================================================================
LOOSE = {"question", "options", "version"}                          # 照卡片的事里带的卡片内容：和旧记录逐字比过，这里不另推


def told_of(e, card):
    """一件事留下要比的：去掉卡片内容；关节只比数。"""
    info = e["info"]
    if info is not None:
        info = {k: list(v.values()) if k == "joints" and isinstance(v, dict) else v for k, v in info.items() if k not in LOOSE and not (card and k in ("place", "finished"))}
    return {**e, "info": info}


def machine(rec, x):
    """逐步的几列、停住移位的命令、报的事、回的话、说的话、采样在哪几步：和另推的比 → [(哪一条, 说明)]。"""
    m, bad, T = rec["meta"], [], len(rec["action_cmd"])
    say = lambda rule, ok, what: None if ok else bad.append((rule, what))
    if x.finish is None or x.steps != T:
        return [("收尾", "该在哪一步结束")]
    say("收尾", m["finish"] == x.finish and m["steps"] == T, "怎么结束的")
    for c, y in (("who", "这一步是谁发的"), ("chunk", "第几口"), ("index", "这一口的第几个")):
        say("谁发的", rec[f"follow_{c}"].astype(int).tolist() == [int(v) for v in x.rows[c]], y)
    say("谁发的", rec["follow_policy"].tolist() == [v == POLICY for v in x.rows["who"]], "哪几步是策略发的")
    say("谁发的", m["dropped"] == [list(v) for v in x.dropped], "扔掉的是哪几个")
    for c in ("stage", "hold", "phase", "instr", "sampled", "lift", "pause", "hand", "count"):
        say("谁发的" if c in ("stage", "sampled") else "手和停住" if c in ("hand", "hold", "phase", "lift", "pause", "instr") else "报的事", rec[c].astype(int).tolist() == [int(v) for v in x.rows[c]], f"{c} 那一列")
    say("谁发的", [(y["step"], WIDE.index(x_) if x_ in WIDE else None) for y, x_ in zip(m["samples"], (x.marks[n]["text"] for _, n in x.samples))] == [(y["step"], y["instr"]) for y in m["samples"]] and [y["step"] for y in m["samples"]] == [s for s, _ in x.samples], "采样在哪几步、照哪句")
    for i, want in enumerate(x.cmds):
        if want is not None and rec["action_cmd"][i].tobytes() != np.asarray(want, np.float64).tobytes():
            bad.append(("停住、移位的命令", WHO[x.rows["who"][i]]))
    card = any(e["instruction"] == "rule-2" for e in m["events"])
    say("报的事", [told_of(e, card) for e in m["events"]] == [told_of(e, card) for e in x.events], "报的事")
    say("报的事", m["commands"] == x.commands, "说出去的话")
    say("回的话", [(y["step"], y["kind"], y["text"], y["word"]) for y in m["told"]] == x.told and [y["text"] for y in m["heard"]] == x.heard, "回的话")
    say("报的事", m["lifts"] == x.lifts and m["start_checks"] == x.checks and m["lock"] == x.lock, "抬手、起始区域、锁")
    say("谁发的", [{**y, "thing": None} for y in m["lines"]] == [{**y, "thing": None} for y in x.marks.values()], "每一句的几个记号")
    return sorted(set(bad))


def ledger(rec, x, b, on):
    """账、策略原来的、实发的、旧的那一列 → [(哪一条, 说明)]。"""
    bad = []
    say = lambda rule, ok, what: None if ok else bad.append((rule, what))
    say("实发的", same(rec["action_cmd"], b["sent"]), "实际送进环境的")
    say("实发的", same(rec["action_policy"], b["given"]), "action_policy 那一列：哪几行、形状、类型、字节")
    say("实发的", same(rec["follow_raw"], b["raw"]), "策略原来的七维")
    if on:
        for c in (*PER_STEP, *ONLY_LIVE, "door", "new", "book"):
            say("账", same(rec[f"follow_{c}"], b[c]), f"{c} 那一列")
        say("账", rec["meta"]["diary"] == b["diary"], "开账、拿起来、门、认，各在第几步")
        idle = np.array(x.rows["who"]) != POLICY
        say("停着的步还在加", not b["a"][idle].any() and not rec["follow_a"][idle].any(), "不是策略发的步多加了")
    else:
        say("账", not any(k in rec for k in ("follow_B", "follow_S", "follow_book")) and rec["meta"]["diary"] is None, "关着的那支有账")
    return bad


def feeds(rec, b, vecs, names, cfg, places_):
    """每一次采样喂的五样，从真的状态和重算的减数另拼，比字节和摘要 → ([(哪一条, 说明)], 比了几次)。vecs：{整句: 指令向量}。"""
    from cerebel.evaluation.align_replay import KEYS, fed
    m, bad, cols = rec["meta"], [], [c if c in rec else c.replace("follow_", "fed_") for c in ("follow_hand", "follow_things", "follow_sites")]
    if [y["step"] for y in m["feeds"]] != list(b["fed"]) or any(len(rec[c]) != len(m["feeds"]) for c in cols):
        return [("喂的五样", "采样的次数")], 0
    objects, sites = m["state_objects"], m["state_sites"]
    for n, y in enumerate(m["feeds"]):
        s, frames, t = y["step"], [], b["row"][y["step"]]
        for j, r in enumerate((max(s - 2, 0), s - 1)):
            f = {k: rec[f"state_{k}"][r].copy() for k in KEYS}
            if t is not None:
                (S, o, away), row = b["fed"][s][j], places_[t]
                f["eef_pos"][:2] = f["eef_pos"][:2] - S
                f["obj_pos"][objects.index(row[0]), :2] = f["obj_pos"][objects.index(row[0]), :2] - o
                for v in row[2]:
                    key, c = ("obj_pos", objects.index(v)) if v in objects else ("site_pos", sites.index(v))
                    f[key][c, :2] = f[key][c, :2] - away
            frames.append(f)
        want = fed(frames, vecs[b["text"][s]], names, cfg)
        bad += [("喂的五样", k) for k in st.FED if y[k] != rs.digest(want[k])]
        bad += [("喂的五样", c) for c, v in zip(cols, (want["proprio"], want["objects"][..., :3], want["sites"][..., :3])) if rec[c].dtype != v.dtype or rec[c][n].tobytes() != v.tobytes()]
    return sorted(set(bad)), len(m["feeds"])


def slides(rec, line, x, vec, num):
    """滑得对：该滑哪几步、为什么停另推；每次平移，以前那份 = 上一步做完的，以后那份 = 照次序加上这一段、速度清零，别的一个没动 → ([(哪一条, 说明)], 几次)。"""
    m, bad, T, z = rec["meta"]["slid"], [], len(rec["action_cmd"]), line["slide"]
    say = lambda what, ok: None if ok else bad.append(("滑", what))
    want, why = due(line, x, T, num)
    at, before, after = rec["follow_slide_step"].tolist(), rec["follow_slide_before"], rec["follow_slide_after"]
    say("该滑哪几步", at == want and (np.flatnonzero(rec["follow_slide"]) + 1).tolist() == want)
    say("滑了几段、为什么停", (m["pieces"], m["why"]) == (len(want), why))
    say("滑的是哪样", (m["what"], m["when"]) == ((None, None) if z is None else (ad.moved(z[1], z[0]), z[2])))
    piece = None if z is None else np.array([vec[0], vec[1], 0.0]) / PARTS
    say("一段多少", m["piece"] == (None if piece is None else piece.tolist()))
    if before.shape != (len(at), WIDTH) or after.shape != before.shape or len(m["hits"]) != len(at) or any(not 1 <= s <= T for s in at):
        return bad + [("滑", "平移前后的状态没有记齐")], 0
    if at:
        (a, b), (c, d) = (st.COLS[ad.moved(z[1], z[0]), w] for w in ("位置", "速度"))
        want_ = before.copy()
        want_[:, a:b], want_[:, c:d] = want_[:, a:b] + piece, 0.0
        say("平移以前，不是上一步做完的那一份", all(same(before[i], rec["flat"][s - 1]) for i, s in enumerate(at)))
        say("平移以后，不是照次序加上这一段", same(want_, after))
    return bad, len(at)


def due(line, x, T, num):
    """→ ([该滑的第几步], 为什么停)。"""
    z = line["slide"]
    if z is None:
        return [], WHY[0]
    who, _, when, ends, which = z
    if when == "start":
        return [], WHY[1]
    first = {"wait": x.plot.f, "stop": x.plot.pressed, "lift": x.mark(0)["lift"]}[when]
    if first is None:
        return [], WHY[{"wait": 3, "stop": 4, "lift": 5}[when]]
    first += num["lifted" if when == "lift" else "stopped"]
    stop = x.mark(which)[ends] if ends else None                    # 发的那一步照样滑，下一步起不滑
    steps = [s for s in range(first + 1, first + num["parts"] + 1) if s <= T and (stop is None or s <= stop)]
    return steps, WHY[2] if len(steps) == num["parts"] else WHY[8] if stop is None else WHY[6 if ends == "shut" else 7]


def point(rec):
    """控制器收到的目标 − 0.05 × 实发的前三维 = 第一个小拍以前记的那个点，每一步每一轴。"""
    p, c = rec["again_point"] if "again_point" in rec else rec["follow_point"], rec["action_cmd"]
    ok = p.shape == (len(c), 3) and (np.abs(rec["goal_pos"] - SPEED * c[:, :3] - p) < 1e-12).all()
    return [] if ok else [("控制器的点", "和目标对不上")]


def sound(rec, x):
    """空值只许在不是策略发的步，而且整行；策略原来的没有超过 ±1；别的数全部有限。"""
    idle, a, bad = np.array(x.rows["who"]) != POLICY, rec["action_policy"], []
    if len(a) != len(idle) or not np.isnan(a[idle]).all() or not np.isfinite(a[~idle]).all():
        bad.append(("空值", "action_policy 的空值不在该在的行"))
    if not np.isfinite(rec["action_cmd"]).all():
        bad.append(("空值", "实发的命令里有坏数"))
    bad += [("空值", f"{k} 有坏数") for k, v in rec.items() if isinstance(v, np.ndarray) and v.dtype.kind == "f" and k not in ("action_policy", "action_cmd") and not np.isfinite(v).all()]
    return bad + [("策略原来的超过 ±1", "有的步超过")] * bool((np.abs(rec["follow_raw"][~idle]) > 1).any())


def lengths(rec, on, flow):
    """每一列的长度；不对就没法往下核。"""
    m, T = rec["meta"], len(rec["action_cmd"])
    per = ["follow_who", "follow_policy", "follow_raw", "follow_chunk", "follow_index", *(f"follow_{c}" for c in ((*PER_STEP, *ONLY_LIVE, "door", "new", "book") if on else ()))]
    per += [*hs.STEP_KEYS, "sampled", "contact_mask"] + (["follow_pred", "follow_point", "follow_slide", "stage", "hold", "phase", "instr", "lift", "pause", "hand", "count"] if flow else [])
    bad = [k for k in per if k not in rec or len(rec[k]) != T] + [k for k in hs.STATE_KEYS if k not in rec or len(rec[k]) != T + 1]
    bad += [k for k in (("follow_chunks", "follow_hand", "follow_things", "follow_sites") if flow else ()) if k not in rec or len(rec[k]) != len(m["samples"])]
    return bad + ([] if m["steps"] == T == m["n_steps"] and not m["missing"] else ["步数，或有没录到的"])


def truth(rec):
    """真的历史、当前状态：采样以前、喂的时候、叫模型以前、以后都没有被改过。"""
    m = rec["meta"]
    return wt.truth(rec if all("hist" in y for y in m["feeds"]) else dict(rec, meta=dict(m, feeds=[])))      # gen2_feel 那次喂的时候没有记历史的摘要


def streams(rec, x, fresh):
    """每一句第一次采样，随机流是这个种子的；别的每一次都往前走了。"""
    S, first = rec["meta"]["samples"], {}
    for y, (_, n) in zip(S, x.samples):
        first.setdefault(n, y["noise"])
    ok = len({y["noise"] for y in S}) == len(S) and all(v == fresh[rec["meta"]["seed"] + n * SEED_STEP] for n, v in first.items())
    return [] if ok else [("随机流", "不是这个种子的，或者没有往前走")]


# ---------------- 甲：和旧记录 ----------------
SKIP = {"off": ("git_commit", "git_dirty", "pid", "seconds", "batch", "old"), "single": ("git_commit", "batch", "seconds", "pid"), "apart": ("git_commit", "batch", "seconds", "pid")}


def as_old(rec, old, batch):
    """和旧记录共有的列逐位相同，旧记录有的一列不少；记的事也相同，只除掉提交号、批次名、用时、进程号 → [(哪一条, 说明)]。"""
    a, b = rec["meta"], old["meta"]
    bad = [k for k in sorted(set(old) - {"meta"}) if k not in rec or not same(rec[k], old[k])]
    return [("和旧记录逐位相同", y) for y in bad + [f"meta 的 {k}" for k in sorted(set(b) - set(SKIP[batch])) if k not in a or a[k] != b[k]]]


P_NAMES = {"walk_raw": "raw", "walk_u": "u", "walk_a": "a", "walk_B": "B", "walk_w": "w", "walk_S": "S", "again_open": "door", "again_seen": "seen", "again_aim": "aim", "again_goal": "away"}


def as_p(rec, old):
    """P 自己的账那几列和这次的 follow_ 逐位相同。"""
    bad = [k for k, c in P_NAMES.items() if not same(old[k], rec[f"follow_{c}"])] + (["again_new"] if (old["again_new"] != (rec["follow_new"] > 0)).any() else []) + (["有的步账不在"] if not rec["follow_book"].all() else [])
    return [("P 的账和这次的相同", y) for y in bad]


def one_old(rec, line, old, regions, places_, times=None, fresh=None):
    """甲的一局 → {n, bad, x, b}。"""
    n, on, flow = Counter(), line["batch"] != "off", line["batch"] == "off"
    bad = [("长度", y) for y in lengths(rec, on, flow)]
    if not flow and "follow_chunks" not in rec and "walk_chunk" in rec:
        rec = dict(rec, follow_chunks=rec["walk_chunk"])
    if bad or "follow_chunks" not in rec:
        return {"n": n, "bad": bad or [("长度", "整口动作")], "x": None, "b": None}
    bad += as_old(rec, old, line["batch"])
    n["旧"] += 1
    try:
        x = Story(rec, regions, Clock(times), places_) if flow else Alone(rec, rec["follow_chunks"])
    except (Unknown, ValueError) as e:
        return {"n": n, "bad": bad + [("收尾", str(e))], "x": None, "b": None}
    if flow:
        bad += machine(rec, x)
        n.update({"报的事": 1, "手": 1})
    else:
        bad += [("谁发的", "有的步不是策略发的，或者次序不对")] * (not (rec["follow_who"] == POLICY).all() or rec["follow_chunk"].tolist() != x.rows["chunk"] or rec["follow_index"].tolist() != x.rows["index"] or bool(rec["meta"]["dropped"]) or x.short or (rec["held"] != 0).any())
    b = books(rec, x, places_, on) | {"text": _texts(x)}
    bad += ledger(rec, x, b, on) + point(rec) + sound(rec, x) + truth(rec)
    if line["batch"] == "single":
        bad += as_p(rec, old)
    if line["batch"] == "apart":
        bad += [("不在表里的也修", "有一步多加了，或者喂的不是真的")] * (bool(rec["follow_a"].any()) or rec["follow_book"].any() or not same(rec["action_cmd"], rec["follow_raw"].astype(np.float64)))
    count(n, rec, x)
    n.update({"超过": 1})
    if fresh is not None:
        bad += streams(rec, x, fresh) if flow else []
    return {"n": n, "bad": bad, "x": x, "b": b, "rec": rec}


def _texts(x):
    """{第几步采样: 给策略的是哪句}。"""
    out, now = {}, None
    for s, _ in x.samples:
        now = x.opens[s][0] if s in x.opens else now
        out[s] = now
    return out


def count(n, rec, x):
    T, who = len(rec["action_cmd"]), np.array(x.rows["who"])
    n.update({"局": 1, "步": T, "策略发的步": int((who == POLICY).sum()), "停住移位的步": int((who != POLICY).sum()), "点": 1, "点 步": T, "历史": len(rec["meta"]["samples"]), "叫": len(rec["meta"]["calls"]), "空值": 1, "空值 行": int((who != POLICY).sum())})
    n.update({f"命令 {WHO[w]}": int((who == w).sum()) for w in range(1, 8)})


# ---------------- 乙 ----------------
def one(rec, line, vec, regions, places_, num, fresh):
    """乙的一局的全部核对，喂的五样、和旧记录比前段、两支之间除外 → {n, bad, x, b}。遇到不过的接着核。"""
    n, on, m = Counter(), line["way"] == ON, rec["meta"]
    bad = [("长度", y) for y in lengths(rec, on, True)]
    if bad:
        return {"n": n, "bad": bad, "x": None, "b": None}
    try:
        plot = Plot(line, num)
        x = Story(rec, regions, plot, places_)
    except (Unknown, ValueError) as e:
        return {"n": n, "bad": [("收尾", str(e))], "x": None, "b": None}
    bad += machine(rec, x)
    if any(k == "收尾" for k, _ in bad):
        return {"n": n, "bad": bad, "x": None, "b": None}
    bad += [("停和滑", "停住那一步、按停那一步、最后一句做完那一步")] * ((m["picked_from"], m["pressed"], m["ended"]) != (plot.f, plot.pressed, plot.end))
    b = books(rec, x, places_, on) | {"text": _texts(x)}
    bad += ledger(rec, x, b, on)
    d, many = slides(rec, line, x, vec, num)
    bad += d + point(rec) + sound(rec, x) + truth(rec) + streams(rec, x, fresh)
    want = {"moved": None, "offset": [0.0, 0.0]} if line["slide"] is None or line["slide"][2] != "start" else {"moved": ad.moved(line["slide"][1], line["slide"][0]), "offset": list(vec)}
    bad += [("摆场景", k) for k, v in want.items() if m["placed"][k] != v]
    count(n, rec, x)
    n.update({"报的事": 1, "手": 1, "滑": 1, "平移": many, "超过": 1, "随机流": 1, "随机流 次": len(m["samples"]), "摆场景": 1, "开账": len(x.opens) if on else 0})
    return {"n": n, "bad": bad, "x": x, "b": b}


def twins(a, b):
    """两支之间：开局的状态、种子、起点、摆的、向量都相同 → [(哪一条, 说明)]。"""
    p, q = a["meta"], b["meta"]
    bad = [k for k in hs.STATE_KEYS if not same(a[k][:1], b[k][:1])] + [k for k in (*hs.WHOLE_KEYS,) if not same(a[k], b[k])] + [k for k in ("seed", "start", "placed") if p[k] != q[k]] + ([] if p["slid"]["piece"] == q["slid"]["piece"] else ["向量"])
    return [("两支之间", y) for y in bad]


def partner(line, e=None):
    """前段和哪个旧记录比：关对 J 的现在，开对 N 的边走边对；没有可比的是 None。"""
    k, e, z = line["scene"], line["episode"], line["slide"]
    first = line["say"][0]
    if first == PICK and k != 1 or line["name"].startswith("接"):
        return None
    a = THING if z and z[2] == "start" else HERE
    return f"{J}/{'here' if a == HERE else 'moved'}/steps/{a}_now_i{k:02d}_ep{e:03d}.npz" if line["way"] == OFF else f"{N}/walk/steps/{a}_walk_i{k:02d}_ep{e:03d}.npz"


def reach(x, line, T, b):
    """前段比到哪一步 → (第几步, 本该比到第几步)。登记里补的读法第 5 条。"""
    first = next((e for e in x.events if e["kind"] in ("picked", "handback", "done")), None)
    info = (first or {}).get("info") or {}
    if line["say"][0] == PICK:
        s = info["stopped_at"] if first and (first["kind"] == "picked" or info.get("window") == "first") else min(T, first["step"] if first else x.steps)
    else:
        s = x.plot.pressed if x.plot.pressed is not None else min(T, first["step"] if first else x.steps)
    r = next((y["step"] for y in b["diary"] if y["what"] == "learn"), None) if line["way"] == ON else None
    return (s if r is None else min(s, r - 1)), s


def front(rec, old, line, x, b):
    """和旧记录同编号逐位比到那一步 → ([(哪一条, 说明)], 比了几步, 是不是提前截断的)。"""
    c, whole = reach(x, line, len(old["action_cmd"]), b)
    raw = old["walk_raw"] if "walk_raw" in old else old["action_policy"]
    bad = [k for k in hs.STATE_KEYS if not same(rec[k][:c + 1], old[k][:c + 1])] + ["策略原来的"] * (not same(rec["follow_raw"][:c], raw[:c])) + ["实发的"] * (not same(rec["action_cmd"][:c], old["action_cmd"][:c]))
    bad += [k for k in hs.WHOLE_KEYS if not same(rec[k], old[k])]
    i, j = (sum(y["step"] <= c for y in z["meta"]["samples"]) for z in (rec, old))
    pick = lambda z, n: [(y["step"], y["hist"], y["noise"]) for y in z["meta"]["samples"][:n]]
    bad += ["采样的步、历史的摘要、随机流"] * (i != j or pick(rec, i) != pick(old, j))
    if line["way"] == ON:                                           # N 有账：账、喂的也该一样
        bad += [k for k, y in (("walk_a", "a"), ("walk_B", "B"), ("walk_S", "S"), ("walk_w", "w")) if not same(rec[f"follow_{y}"][:c], old[k][:c])]
        f = lambda z, n: [{k: y[k] for k in st.FED} for y in z["meta"]["feeds"][:n]]
        bad += ["喂的五样的摘要"] * (f(rec, i) != f(old, j))
    return [("和旧记录的前段", y) for y in bad], c, c < whole


def matched(old, line):
    """旧记录是不是该配的那一局。"""
    m, k, e, z = old["meta"], line["scene"], line["episode"], line["slide"]
    want = {"layout": THING if z and z[2] == "start" else HERE, "way": "now" if line["way"] == OFF else "walk", "instr": k, "episode": e, "seed": ad.SEED + ad.STEP * k + e, "start": e % ad.STARTS, "git_dirty": False}
    return [("旧记录配没配对", f"{y} 不对") for y, v in want.items() if m.get(y) != v]


def source(line):
    """滑的向量从哪一局读。"""
    who, k, *_ = line["slide"]
    return f"{N}/walk/steps/{who}_walk_i{k:02d}_ep{line['episode']:03d}.npz"


# ======================================================================
# 一局一支
# ======================================================================
ROBOT, ROBOT_ROOT = ("robot0_", "gripper0_", "mount0_"), "robot0_base"
BUMP_MM, BUMP_DEG = 20.0, 30.0
FAILS = ("没拿起来", "没拿稳", "放超时", "没退开", "被拒", "步数满", "别的")
HALTED = ("按了", "一直没近", "没拿起来", "早早做完了", "没走到")
NAMES = {BOWL: "碗", CHEESE: "奶酪", BOTTLE: "酒瓶", PLATE: "盘子", COOK: "炉口", TOP: "柜顶"}
HIT_BY = tuple(wt.FIXED)                                            # 柜子、酒架、炉子
KEYS = ("won", "ever", "last", "kind", "begun", "said", "whole", "stuck", "steps", "bump", "tipped", "pieces", "why", "robot", "other", "drift", "f", "pressed", "halted", "before", "mends", "news", "both", "out", "moves", "touch")
KEY_SAY = dict(zip(KEYS, ("报没报完成", "曾经成立", "末帧成立", "停在哪一步", "后一句启动没有", "各句说没说、做没做成", "整串走完没有", "放好以后没退开", "几步", "碰倒别的，末帧", "碰倒别的，途中", "滑了几段", "为什么停", "滑的时候碰着机器人", "滑的时候碰着别的", "两次平移之间自己走掉多少", "开始停住等的那一步", "按停那一步", "按停没有，为什么没有", "停以前就合了、张了", "继续时补量", "照旧认了几次", "同一步里两样都有几次", "开头太远太高的是哪样", "移位", "路上碰着什么")))


def knocked(rec, free):
    """剧本没有要动的东西，比开局挪了 2 厘米以上（三维），或者原来朝上的轴歪了 30 度以上 → (末帧, 途中任何一帧)。"""
    O, Q, over = rec["state_obj_pos"], rec["state_obj_quat"], np.zeros(len(rec["state_obj_pos"]), bool)
    for i, o in enumerate(rec["meta"]["state_objects"]):
        if o not in free:
            over |= (1000 * np.linalg.norm(O[:, i] - O[0, i], axis=1) >= BUMP_MM) | (wt.lean(Q[0, i], Q[:, i]) >= BUMP_DEG)
    return bool(over[-1]), bool(over.any())


def touched(rec, a, b):
    """第 a～b 步里手臂和爪子碰着的刚体名。"""
    B, C, S = rec["follow_cap_bodies"].tolist(), rec["follow_cap_contact_body"], rec["follow_cap_contact_step"]
    robot, out = [x.startswith(ROBOT) for x in B], set()
    for i, j in {tuple(v) for v in C[(S >= a - 1) & (S < b)].tolist()}:
        if robot[i] != robot[j]:
            out.add(B[j] if robot[i] else B[i])
    return out


def hits(rec, free):
    """整局手臂和爪子碰着的：柜子、酒架、炉子，和剧本没有要动的东西。"""
    names = touched(rec, 1, len(rec["action_cmd"]))
    out = {next((w for w, head in wt.FIXED.items() if x.startswith(head)), None) for x in names} - {None}
    return sorted(out, key=HIT_BY.index) + ["别的东西"] * any(x.removesuffix("_main") in rec["meta"]["state_objects"] and x.removesuffix("_main") not in free for x in names)


def fail_kind(x):
    """没做成的停在哪一步。"""
    why = x.finish.split(":")
    if why[0] == "refused":
        return "被拒"
    if why[0] == "max_total_steps":
        return "步数满"
    if why[0] != "handback":
        return "别的"
    carried = x.held or x.text == PICK                              # 手里拿稳了再放的；拿起那句自己报没拿起来
    return {"unsure": "没拿稳", "not_clear": "没退开", "not_picked": "没拿起来", "timeout": "放超时" if carried or x.mark(x.n)["lift"] is not None or x.say_ not in x.things else "没拿起来"}[why[1]]


def halted(line, x):
    """按停没有；没有的，为什么没走到该按的那一步。"""
    if not line["stop"]:
        return None
    if x.plot.pressed is not None:
        return HALTED[0]
    if line["stop"] == "near" and x.mark(0)["near"] is None:
        return HALTED[1]
    if line["stop"] == "held" and x.mark(0)["lift"] is None:
        return HALTED[2]
    return HALTED[3] if x.plot.made else HALTED[4]


def drift(rec, line):
    """上一次平移以后、这一次平移以前，物理自己走掉的，最多几毫米。只滑了一段的是 0，没滑的是空的。"""
    z, before, after = line["slide"], rec["follow_slide_before"], rec["follow_slide_after"]
    if not len(before):
        return None
    a, b = st.COLS[ad.moved(z[1], z[0]), "位置"]
    return max((1000 * float(np.linalg.norm(v)) for v in before[1:, a:b] - after[:-1, a:b]), default=0.0)


def arm(rec, line, x, b):
    done, pred, T = {e["instruction"]: e["step"] for e in x.events if e["kind"] == "done"}, rec["follow_pred"], len(rec["action_cmd"])
    judge = [WHOLE[w] for w in line["judge"]]
    col = lambda t: pred[:, PREDS.index(t)]
    won = all(t in done for t in judge)
    asked = [c["instruction"] for c in x.commands if c["kind"] in ("instruct", "switch")]
    words = [*line["say"][:2], *([line["then"][2:]] if line["stop"] == "swap" else []), *line["say"][2:]]
    words = [w if w in WHOLE else f"放到{w}" for w in words]
    said = [[w, WHOLE[w] in asked, any(e["kind"] == "picked" for e in x.events) if w == PICK else WHOLE[w] in done] for w in words]
    end, ever = knocked(rec, line["free"])
    z, m = line["slide"], rec["meta"]["slid"]
    mark = {"far": (0, "shut"), "near": (0, "shut"), "held": (0, "let"), "swap": (1, "open")}.get(line["stop"])
    p = x.plot.pressed
    before = None if p is None else (lambda s: s is not None and s <= p)(x.mark(mark[0])[mark[1]])
    learn = [e for e in b["diary"] if e["what"] == "learn"]
    out = [NAMES[places()[e["text"]][i]] for e in b["diary"] if e["what"] == "open" and e["out"] for i in (0, 1) if e["out"][i] and not (i == 0 and e["carried"])]
    return {"won": won, "ever": all(bool(col(t).any()) for t in judge), "last": all(bool(col(t)[-1]) for t in judge), "kind": None if won else fail_kind(x), "begun": WHOLE[line["say"][1]] in asked if len(judge) == 2 else None, "said": said, "whole": x.finish == "剧本走完", "stuck": x.finish == "handback:not_clear", "steps": T, "bump": end, "tipped": ever,
            "pieces": m["pieces"], "why": m["why"], "robot": any(ROBOT_ROOT in h for h in m["hits"]) if z and z[2] != "start" else None, "other": any(set(h) - {ROBOT_ROOT} for h in m["hits"]) if z and z[2] != "start" else None, "drift": drift(rec, line), "f": x.plot.f, "pressed": p, "halted": halted(line, x), "before": before,
            "mends": [mended(rec, line, x, b, e) for e in learn if e["late"]], "news": len(learn) - sum(e["late"] for e in learn), "both": int((b["new"] == 3).sum()), "out": out, "moves": [[SHORT.get(c["instruction"], c["instruction"]), c["steps"], 1000 * c["dist_after"]] for c in x.checks if c["repositioned"]], "touch": hits(rec, line["free"])}


def mended(rec, line, x, b, e):
    """继续时补的一次 → [哪一种, 到合爪（张爪）命令以前还欠几毫米, 停着时手碰没碰着它, 停着时它净动了几毫米]。没有再合（张）的，欠多少是空的。

    还欠 = 补完以后、发那条命令以前，要凑到的 − 已经多走的。已经多走的是上一步末的 S；要凑到的平时也是上一步末的 aim，可是继续的头一步就发那条命令的，补量在这一步开头，上一步末的还是补以前的，要用刚补完的。"""
    s, which = e["step"], e["which"]
    y = x.marks[max(n for n, v in x.marks.items() if v["from"] <= s)]
    at = y["shut"] if which == THING else next((d["step"] for d in b["diary"] if d["what"] == "over" and d["step"] > s), None)
    row = places()[CARRIER if y["text"] == PICK else y["text"]]
    name, p = row[0] if which == THING else row[1], x.plot.pressed
    V = at_of(rec, name)
    now = [np.array(d["off"]) for d in b["diary"] if d["what"] == "learn" and d["late"] and at is not None and d["step"] == at - 1]
    aim = None if at is None else now[-1] if now else b["aim"][at - 2]
    return [which, None if at is None else 1000 * float(flat2(aim - b["S"][at - 2])), any(v.startswith(name) for v in touched(rec, p + 1, s)), 1000 * float(flat2(V[s][:2] - V[p][:2]))]


def row_of(line, arms):
    return {"batch": line["batch"], "cell": line["cell"], "scene": line["scene"], "episode": line["episode"], "start": line["episode"] % ad.STARTS, "arms": arms}


def steps_of(rows):
    """逐局的每一项，另写的脚本要一个一个对上。"""
    return {f"{r['batch']} {r['cell']} {w} {r['episode']}": [r["arms"][w][c] for c in KEYS] for r in rows for w in (OFF, ON)}


# ======================================================================
# 判据
# ======================================================================
ALL = [("calm", c) for c in ("wait_1", "wait_5", "wait_9", "swap_9", "chain_2_1", "chain_9_2", "near_1", "near_7", "held_9")] + [("moved", c) for c in ("start_1", "start_5", "start_9", "wait_9", "swap_9", "chain_2_1", "chain_9_2", "far_1", "far_2", "far_7", "held_7", "held_9", "near_1", "near_2", "near_7")]
of = lambda *names: [("moved", c) for c in names]
GROUPS = {"一": ALL[:9], "二甲": of("start_1", "start_5", "start_9"), "二乙": of("wait_9", "swap_9"), "三": of("chain_2_1", "chain_9_2"), "四甲": of("far_1", "far_2", "far_7"), "四乙": of("held_7", "held_9"), "五": ALL, "六": of("near_1", "near_2", "near_7")}
TOLD = {"一": "平时不带坏", "二甲": "开始以前就挪了", "二乙": "等着、停着换地方的时候挪了", "三": "做前一句的时候挪了", "四甲": "喊停的时候挪了，手还远", "四乙": "喊停的时候挪了，正拿着走", "五": "碰倒别的（末帧）", "六": "喊停的时候挪了，手已经近了"}
FIVE_OF = {"二": GROUPS["二甲"] + GROUPS["二乙"], "四": GROUPS["四甲"] + GROUPS["四乙"]}      # 预测里“二”“四”的差，按原来那五格等权
PAIRS = {"一": 1800, "二甲": 300, "二乙": 200, "三": 200, "四甲": 300, "四乙": 200, "五": 3300, "六": 300}
label = lambda c: " ".join(c)


def picks():
    return np.random.default_rng(SEED_DRAW).integers(0, ad.STARTS, (DRAWS, len(INSTR), ad.STARTS))


def pairs(rows, cell, key):
    return [(r["start"], int(r["arms"][ON][key]), int(r["arms"][OFF][key])) for r in rows if (r["batch"], r["cell"]) == cell]


def contrast(rows, cells, pick, key="won"):
    """开 − 关，格与格等权 → {n, on, off, lost, won, diff, lo, hi, each: {格: …加 p、flip}}。lost：关着成、开着没成的。"""
    G = {label(c): ({(r["batch"], r["cell"]): r["scene"] for r in rows}[c], pairs(rows, c, key)) for c in cells}
    tally = lambda g: {"n": len(g), "on": sum(a for _, a, _ in g), "off": sum(b for *_, b in g), "lost": sum(a < b for _, a, b in g), "won": sum(a > b for _, a, b in g)}
    d = lambda g: [(s, a - b) for s, a, b in g]
    each = {c: tally(g) | wt.spread([(k, d(g))], pick) | {"p": mcnemar_exact(tally(g)["won"], tally(g)["lost"]), "flip": wt.flip(d(g))} for c, (k, g) in G.items()}
    return {**{y: sum(v[y] for v in each.values()) for y in ("n", "on", "off", "lost", "won")}, **wt.spread([(k, d(g)) for k, g in G.values()], pick), "each": each}


def passes(c, i):
    """正好碰线算没过；没有区间也算没过。"""
    end, most = LINE[i]
    return bool(c[end] is not None and (c[end] < most if end == "hi" else c[end] > most))


def tests(rows, pick):
    C = {i: contrast(rows, GROUPS[i], pick, "bump" if i == "五" else "won") for i in LINE}
    return C, {i: passes(C[i], i) for i in LINE}


# ======================================================================
# 只描述的
# ======================================================================
half = lambda v: float(np.median(v)) if len(v) else None


def three(rows, pick):
    """三种数法并排：报完成、曾经成立、末帧成立。每一格两支各多少，差；按几组合起来的差和两端。"""
    out = {}
    for c in ALL:
        G = {key: pairs(rows, c, key) for key in ("won", "ever", "last")}
        out[label(c)] = {key: {"on": sum(a for _, a, _ in g), "off": sum(b for *_, b in g), "diff": Fraction(100 * sum(a - b for _, a, b in g), len(g))} for key, g in G.items()}
    more = {i: {key: {y: v[y] for y in ("diff", "lo", "hi")} for key in ("ever", "last") for v in [contrast(rows, GROUPS[i], pick, key)]} for i in LINE if i != "五"}
    return out, more


def describe(rows):
    """每一格、每一支：停在哪一步、各句做成多少、整串走完多少、滑、补、移位、碰着什么、几步。"""
    out = {}
    for c in ALL:
        mine = [r for r in rows if (r["batch"], r["cell"]) == c]
        n, D = len(mine), {}
        for w in (OFF, ON):
            A = [r["arms"][w] for r in mine]
            y = {"n": n, **{f"停在 {k}": sum(a["kind"] == k for a in A) for k in FAILS}, "后一句没启动": sum(a["begun"] is False for a in A), "整串走完": sum(a["whole"] for a in A), "步数": half([a["steps"] for a in A]), "碰倒 末帧": sum(a["bump"] for a in A), "碰倒 途中": sum(a["tipped"] for a in A), "没退开": sum(a["stuck"] for a in A)}
            for i in range(len(A[0]["said"])):
                word = f"第 {i + 1} 句 {A[0]['said'][i][0]}"
                y |= {f"{word} 说了": sum(a["said"][i][1] for a in A), f"{word} 成了": sum(a["said"][i][2] for a in A)}
            y |= {f"滑 {k}": sum(a["why"] == k for a in A) for k in WHY[2:]} | {"滑 段数": sum(a["pieces"] for a in A), "滑 碰着机器人": sum(bool(a["robot"]) for a in A), "滑 碰着别的": sum(bool(a["other"]) for a in A), "滑 自己走掉最多": max((a["drift"] for a in A if a["drift"] is not None), default=None)} if c[0] == "moved" else {}
            y |= {f"按停 {k}": sum(a["halted"] == k for a in A) for k in HALTED} | {"停以前就合了、张了": sum(bool(a["before"]) for a in A)}
            y |= {f"碰着 {k}": sum(k in a["touch"] for a in A) for k in (*HIT_BY, "别的东西")}
            moves = [v for a in A for v in a["moves"]]
            y |= {"移位 次": len(moves), "移位 步": half([v[1] for v in moves]), "移位 完了离多远": half([v[2] for v in moves]), "移位 完了最远": max((v[2] for v in moves), default=None)}
            if w == ON:
                mends = [v for a in A for v in a["mends"]]
                y |= {"补 局": sum(bool(a["mends"]) for a in A), "补 次": len(mends), "补 还欠": half([v[1] for v in mends if v[1] is not None]), "补 没等到合张": sum(v[1] is None for v in mends), "照旧认 次": sum(a["news"] for a in A), "照旧认 局": sum(a["news"] > 0 for a in A), "两样都有 局": sum(a["news"] > 0 and bool(a["mends"]) for a in A)}
                y |= {f"出界 {k}": sum(k in a["out"] for a in A) for k in NAMES.values()}
            D[w] = y
        if c[0] == "moved":
            full = lambda a: a["pieces"] == PARTS
            both = [(full(r["arms"][ON]), full(r["arms"][OFF])) for r in mine]
            D["两支"] = {"都滑满": sum(a and b for a, b in both), "只有开滑满": sum(a and not b for a, b in both), "只有关滑满": sum(b and not a for a, b in both), "都没滑满": sum(not a and not b for a, b in both), "两支停以前都没合没张": sum(all(r["arms"][w]["before"] is False for w in (OFF, ON)) for r in mine)}
            D["都滑满的"] = {"n": sum(a and b for a, b in both), "on": sum(r["arms"][ON]["won"] for r, (a, b) in zip(mine, both) if a and b), "off": sum(r["arms"][OFF]["won"] for r, (a, b) in zip(mine, both) if a and b)}
        out[label(c)] = D
    return out


def stray(rows):
    """没安排滑、却补了的，一次一行：[哪一格, 编号, 哪一种, 停着时手碰没碰着, 净动几毫米]。"""
    return [[label((r["batch"], r["cell"])), r["episode"], v[0], v[2], v[3]] for r in rows if r["batch"] == "calm" for v in r["arms"][ON]["mends"]]


def report(rows):
    pick = picks()
    C, ok = tests(rows, pick)
    three_, more = three(rows, pick)
    calm = {label(c): C["一"]["each"][label(c)]["diff"] for c in GROUPS["一"]}
    five = {i: {y: v[y] for y in ("n", "on", "off", "diff", "lo", "hi")} for i, cells in FIVE_OF.items() for v in [contrast(rows, cells, pick)]}
    return {"tests": C, "ok": ok, "halt": sorted(c for c, d in calm.items() if d <= STOP_LINE), "three": three_, "three groups": more, "five": five, "cells": describe(rows), "stray": stray(rows)}


# ======================================================================
# 预测、怎么读
# ======================================================================
BETS = {"Claude": {"一": (True, 0.5, 6.0), "二": (True, 45, 65), "三": (True, 40, 60), "四": (True, 45, 68), "五": (True, -1.0, 1.5), "六": (True, 14, 36), "酒瓶": (40, False)},
        "Astra": {"一": (True, 0, 5), "二": (True, 42, 62), "三": (True, 32, 55), "四": (True, 38, 60), "五": (True, -0.8, 1.2), "六": (False, 2, 16), "酒瓶": (45, True)}}      # (过不过, 差从几到几)；酒瓶：开着做成低于百分之几，要不要没有并列


def predictions(R):
    """→ [(谁, 第几条, 怎么说的, 实际, 对不对)]。按点估计判，“之间”含两端。"""
    C, ok, out = R["tests"], R["ok"], []
    near = {c: Fraction(100 * v["on"], v["n"]) for c, v in C["六"]["each"].items()}
    for who, bets in BETS.items():
        for n, (i, bet) in enumerate(bets.items(), 1):
            if i == "酒瓶":
                mine, rest = near["moved near_2"], [v for c, v in near.items() if c != "moved near_2"]
                right = mine < bet[0] and (mine < min(rest) if bet[1] else mine <= min(rest))
                out.append((who, n, f"停·近的酒瓶那格开着做成低于 {bet[0]}%，三格里最低{'，没有并列' if bet[1] else ''}", f"{float(mine):.1f}%，另两格 {'、'.join(f'{float(v):.1f}%' for v in rest)}", right))
                continue
            passed = all(ok[j] for j in ok if j == i or i in FIVE_OF and j in (f"{i}甲", f"{i}乙"))
            diff = R["five"][i]["diff"] if i in FIVE_OF else C[i]["diff"]
            say = f"第{i}条{'过' if bet[0] else '不过'}，差在 {bet[1]:+g}～{bet[2]:+g}"
            out.append((who, n, say, f"{'过' if passed else '没过'}，{float(diff):+.2f}", passed == bet[0] and Fraction(str(bet[1])) <= diff <= Fraction(str(bet[2]))))
    return out


def reading(R):
    """照设计第 7 节怎么读 → [[看到什么, 怎么读]]。"""
    ok, seven, out = R["ok"], [i for i in MAIN7 if not R["ok"][i]], []
    if not seven:
        out.append(["前七条都过，没碰停点", "在这几种情形里，开着救得回来，平时不带坏。提议给打字入口加选项，由 Jingqi 定"] if not R["halt"] else ["前七条都过，碰了停点", f"先不提议打开，查这几格：{'、'.join(R['halt'])}"])
    if not ok["一"]:
        out.append(["第一条没过", "没证明不带坏，不开。看是停、换还是接"])
    if seven and set(seven) & {"二甲", "二乙", "三", "四甲", "四乙"}:
        out.append([f"{'、'.join(i for i in seven if i not in ('一', '五'))}没过", "那种情形没证明救得回来，别的照说。先查账，再查是不是来不及、滑没滑成"])
    if not ok["五"]:
        out.append(["第五条没过", "没证明不多碰倒，不开"])
    bottle = R["tests"]["六"]["each"]["moved near_2"]
    if not ok["六"]:
        out.append(["第六条没过", "手近了才挪的，照现在的补法没证明够。下一份试“先把手平移过去，再接着做”（J 的办法）"])
    else:
        out.append(["第六条过", f"酒瓶那格开着 {bottle['on']}/{bottle['n']}、关着 {bottle['off']}/{bottle['n']}；要是几乎救不回来，照写，照样值得试“先平移”"])
    return out


def numbers(R):
    """报表里的数，摊平成 {名字: 数}：另写的脚本从原始记录重算，要全都对得上。"""
    out = {}

    def put(head, v):
        for k, x in v.items():
            put(f"{head} {k}", x) if isinstance(x, dict) else out.__setitem__(f"{head} {k}", x)
    put("R", {k: v for k, v in R.items() if k not in ("halt", "stray")})
    return wt.tame(out | {"R halt": R["halt"], "R stray": R["stray"], **{f"预测 {w} {n}": right for w, n, *_, right in predictions(R)}})


# ======================================================================
# 报表
# ======================================================================
pc = lambda v, f="+.1f": "—" if v is None else format(float(v), f)
TITLE = {**{label(("calm", k)): v for k, v in zip(("wait_1", "wait_5", "wait_9", "swap_9", "chain_2_1", "chain_9_2", "near_1", "near_7", "held_9"), ("没挪 等·炉子", "没挪 等·柜顶", "没挪 等·盘子", "没挪 换·盘子", "没挪 接·瓶碗", "没挪 接·碗瓶", "没挪 停·近 #1", "没挪 停·近 #7", "没挪 停·拿着 #9"))},
         **{label(("moved", k)): v for k, v in zip(("start_1", "start_5", "start_9", "wait_9", "swap_9", "chain_2_1", "chain_9_2", "far_1", "far_2", "far_7", "held_7", "held_9", "near_1", "near_2", "near_7"), ("开局·炉子", "开局·柜顶", "开局·盘子", "等·盘子", "换·盘子", "接·瓶碗", "接·碗瓶", "停·远 #1", "停·远 #2", "停·远 #7", "停·拿着 #7", "停·拿着 #9", "停·近 #1", "停·近 #2", "停·近 #7"))}}


def verdict(R, i):
    c, (end, most) = R["tests"][i], LINE[i]
    return [f"{i}、{TOLD[i]}", f"{len(c['each'])} 格 {c['n']:,} 对", f"{c['on']:,} / {c['off']:,}", pc(c["diff"]), f"{pc(c['lo'], '+.2f')}～{pc(c['hi'], '+.2f')}", f"{'下' if end == 'lo' else '上'}界 {'>' if end == 'lo' else '<'} {most:+d}", "**过**" if R["ok"][i] else "**没过**"]


def lines(R):
    out, C, D, name = [], R["tests"], R["cells"], TITLE.get
    add = lambda *v: out.extend([*v, ""])
    add("## 七条主判", "开 − 关，百分点，格与格等权；95% 区间按 50 个起点整簇重抽一万次。碰线算没过。")
    head = ["", "几格几对", "开 / 关", "差", "95% 区间", "线", "过没过"]
    add(*hs.table(head, [verdict(R, i) for i in MAIN7]))
    add(f"七条{'都过' if all(R['ok'][i] for i in MAIN7) else '没有都过：' + '、'.join(i for i in MAIN7 if not R['ok'][i]) + '没过'}。" + f"工程停点（没挪的 9 格里，哪一格开着低 8 个百分点或者更多）：{'碰了：' + '、'.join(name(c) for c in R['halt']) if R['halt'] else '没有碰到'}。这些差都是整套剧本的效果，里面有没滑成的局。")
    add("## 第六条，单独算", *hs.table(head, [verdict(R, "六")]), "")
    add("## 每一格", "做成 = 要判的那句中间层报了完成。丢 = 关着成、开着没成；救 = 关着没成、开着成。McNemar 精确检验、按起点整簇翻符号都没有校正，只当描述。")
    add(*hs.table(["格", "开", "关", "差", "95% 区间", "丢", "救", "McNemar", "翻符号"], [[name(c), f"{v['on']}/{v['n']}", f"{v['off']}/{v['n']}", pc(v["diff"]), f"{pc(v['lo'])}～{pc(v['hi'])}", v["lost"], v["won"], pc(v["p"], ".4f"), pc(v["flip"], ".4f")] for i in ("一", "二甲", "二乙", "三", "四甲", "四乙", "六") for c, v in C[i]["each"].items()]))
    add("## 三种数法并排", "报完成是主数；曾经成立看整局每一个环境步，末帧成立看结束那一步，后两样只描述。")
    add(*hs.table(["格", "报完成 开/关", "差", "曾经成立 开/关", "差", "末帧成立 开/关", "差"], [[name(c), *(x for k in ("won", "ever", "last") for x in (f"{v[k]['on']}/{v[k]['off']}", pc(v[k]["diff"])))] for c, v in R["three"].items()]))
    add(*hs.table(["几格合起来", "报完成", "曾经成立", "末帧成立"], [[f"{i}、{TOLD[i]}", *(f"{pc(v['diff'])}（{pc(v['lo'])}～{pc(v['hi'])}）" for v in (C[i], R["three groups"][i]["ever"], R["three groups"][i]["last"]))] for i in LINE if i != "五"]))
    add("## 没做成的停在哪一步", *hs.table(["格", "支", *FAILS, "后一句没启动", "放好以后没退开"], [[name(c), {"on": "开", "off": "关"}[w], *(v[w][f"停在 {k}"] for k in FAILS), v[w]["后一句没启动"], v[w]["没退开"]] for c, v in D.items() for w in (ON, OFF)]))
    add("## 各句做成多少，整串走完多少", "每句列成了几局 / 说了几局；拿起碗的“成了”是报了拿稳。")
    say = lambda v: "；".join(f"{k.split(' ', 3)[3].removesuffix(' 成了')} {v[k]}/{v[k.replace(' 成了', ' 说了')]}" for k in v if k.endswith(" 成了"))
    add(*hs.table(["格", "开", "关", "整串走完 开/关", "步数中位 开/关"], [[name(c), say(v[ON]), say(v[OFF]), f"{v[ON]['整串走完']}/{v[OFF]['整串走完']}", f"{pc(v[ON]['步数'], '.1f')}/{pc(v[OFF]['步数'], '.1f')}"] for c, v in D.items()]))
    moved = {c: v for c, v in D.items() if c.startswith("moved") and "start" not in c}
    add("## 滑了多少", *hs.table(["格", "两支都滑满", "只有开", "只有关", "都没滑满", "都滑满的：开/关/对", "按停以前就合了、张了 开/关", "两支按停以前都没合没张的对", "碰着机器人 开/关", "碰着别的 开/关", "两次平移之间自己走掉最多，毫米 开/关"], [[name(c), *(v["两支"][k] for k in ("都滑满", "只有开滑满", "只有关滑满", "都没滑满")), f"{v['都滑满的']['on']}/{v['都滑满的']['off']}/{v['都滑满的']['n']}", f"{v[ON]['停以前就合了、张了']}/{v[OFF]['停以前就合了、张了']}", v["两支"]["两支停以前都没合没张"] if v[ON]["按停 按了"] else "—", *(f"{v[ON][k]}/{v[OFF][k]}" for k in ("滑 碰着机器人", "滑 碰着别的")), f"{pc(v[ON]['滑 自己走掉最多'], '.2f')}/{pc(v[OFF]['滑 自己走掉最多'], '.2f')}"] for c, v in moved.items()]))
    stops = {c: v for c, v in D.items() if any(v[ON][f"按停 {k}"] for k in HALTED)}
    add("按停没有，没按的为什么：", *hs.table(["格", *(f"{k} 开/关" for k in HALTED)], [[name(c), *(f"{v[ON][f'按停 {k}']}/{v[OFF][f'按停 {k}']}" for k in HALTED)] for c, v in stops.items()]))
    add("为什么没滑满：", *hs.table(["格", "支", *WHY[2:]], [[name(c), {"on": "开", "off": "关"}[w], *(v[w][f"滑 {k}"] for k in WHY[2:])] for c, v in moved.items() for w in (ON, OFF)]))
    add("## 开着的那支：补量和认", "补 = 继续的那一刻补量；还欠 = 补完到合爪（拿着的是张爪）命令以前，上次认的减已经多走的，中位，毫米。")
    add(*hs.table(["格", "补 局/次", "还欠", "没等到合爪、张爪", "照旧认 局/次", "两样都有的局", *(f"出界没管：{k}" for k in NAMES.values())], [[name(c), f"{v[ON]['补 局']}/{v[ON]['补 次']}", pc(v[ON]["补 还欠"], ".1f"), v[ON]["补 没等到合张"], f"{v[ON]['照旧认 局']}/{v[ON]['照旧认 次']}", v[ON]["两样都有 局"], *(v[ON][f"出界 {k}"] for k in NAMES.values())] for c, v in D.items()]))
    add(f"没安排滑、却补了的 {len(R['stray'])} 次：" + ("；".join(f"{name(c)} {e} 号，{'要抓的' if w == THING else '目的地'}{'，手碰着' if hit else '，手没碰'}，净动 {mm:.1f} 毫米" for c, e, w, hit, mm in R["stray"]) or "没有") + "。")
    add("## 移位", "移完离起始区域多远，毫米；都是第一句以后的，花几步取中位。", *hs.table(["格", "次 开/关", "花几步 开/关", "完了离多远，中位 开/关", "最远 开/关"], [[name(c), f"{v[ON]['移位 次']}/{v[OFF]['移位 次']}", *(f"{pc(v[ON][k], '.1f')}/{pc(v[OFF][k], '.1f')}" for k in ("移位 步", "移位 完了离多远", "移位 完了最远"))] for c, v in D.items() if v[ON]["移位 次"] or v[OFF]["移位 次"]]))
    add("## 碰倒别的，路上碰着什么", "碰倒：剧本没有要动的东西。路上：整局手臂和爪子碰着的，几局。", *hs.table(["格", "碰倒 末帧 开/关", "碰倒 途中 开/关", *(f"{k} 开/关" for k in (*HIT_BY, "别的东西"))], [[name(c), *(f"{v[ON][k]}/{v[OFF][k]}" for k in ("碰倒 末帧", "碰倒 途中", *(f"碰着 {k}" for k in (*HIT_BY, "别的东西"))))] for c, v in D.items()]))
    add("## 预测", "按点估计判，“之间”含两端，连着写的都对才算；“二”“四”的差按那五格等权。", *hs.table(["谁", "第几条", "怎么猜的", "实际", "对不对"], [[w, n, say_, got, "对" if right else "不对"] for w, n, say_, got, right in predictions(R)]))
    add("## 照第 7 节怎么读", *hs.table(["看到什么", "怎么读，下一步"], reading(R)))
    return out


if __name__ == "__main__":
    from cerebel.evaluation import inflow_synth
    inflow_synth.main()
