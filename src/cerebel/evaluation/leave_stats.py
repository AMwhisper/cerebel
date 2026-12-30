"""放完先退开（S）的核对、数法、判据、预测、报表（设计见 docs/gen2/leave.md 第 4～8 节和登记）。离线读逐步记录，不载入中间层；转动用 scipy，为了和正式的逐位相同；只有 feeds 要用 torch 拼五样，叫到的时候才载入。

和跑批那边分开写的，都不从 leave_design、leave、leave_flow、runtime/leave 取：
registered  该跑哪些：格子、场景、规模、怎么说从设计原文和登记读；规矩里的数也从登记读（rules）
Tale        R 核对用的那台状态机（inflow_stats.Story：谁发的、停住移位的命令、手的状态、报的事、回的话、怎么收尾，都从真的状态、整口动作、说的话正着推），移位换成照登记另写的：z0、走过了、松手、离开、没退开
            用的是 inflow_stats 的一份自己的拷贝（RULES），词表加上三句；R 的那份一个字不动
one         一局的全部核对；as_old 和 R 的旧记录整局比；front 比到开始移位那一步；twins 两支之间
row_of      一局一行；tests 五条；report、predictions、reading、lines
时间：环境步从 1 数，按步的数组第 s 步在第 s − 1 行，状态的第 s 行是第 s 步执行之后（X[s]），第 0 行是起始。
"""
import importlib.util
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import inflow_stats as r_stats
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation.follow import mcnemar_exact
from cerebel.evaluation.inflow_stats import BOTTLE, BOWL, PLATE

DOC = Path(__file__).resolve().parents[3] / "docs/gen2/leave.md"
OLD = "runs/gen2_inflow/calm"                                       # R 关着的旧记录
CHECK, MAIN = "check", "main"
NOW, LEAVE, LET_GO, HALF = "now", "leave", "open", "half"
SCALE = {}                                                          # 缩小的假批次才用：{设计里的个数: 缩小以后的}
OPEN_DRAWER, BOWL_IN, BOTTLE_RACK = "open the top drawer of the cabinet", "put the bowl in the top drawer of the cabinet", "put the wine bottle on the rack"
MORE = {"打开上层抽屉": OPEN_DRAWER, "把碗放进上层抽屉": BOWL_IN, "把酒瓶放到酒架": BOTTLE_RACK}      # 次序就是 leave_pred 的列
SCENES = (1, 2, 3, 8, 9, 10)                                        # 重抽表第二维
SEED_DRAW, DRAWS = 20271230, 10_000
LINE = {"一": ("lo", 10), "二": ("lo", 10), "三": ("lo", 10), "四": ("lo", -5), "五": ("hi", 2)}      # 哪一头、哪条线，百分点
STOP_LINE = -8
BACK_BY, STAND = 0.030, 30.0                                        # 回到位：离起始区域不到几米；还站着：歪不到几度
HAND, SHELF, GLASS = "gripper0_", "wooden_cabinet_1_cabinet_top", f"{BOTTLE}_main"      # 手；上层抽屉；酒瓶
same = hs.same


def _own_rules():
    """inflow_stats 的一份自己的拷贝：词表、谓词加上这次的三句。"""
    spec = importlib.util.spec_from_file_location("cerebel.evaluation.inflow_stats_of_leave", r_stats.__file__)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.WHOLE = {**m.WHOLE, **MORE}
    m.SHORT = {v: k for k, v in m.WHOLE.items()}
    m.PREDS = (*m.PREDS, *MORE.values())
    return m


RULES = _own_rules()
WHOLE, SHORT, PREDS = RULES.WHOLE, RULES.SHORT, RULES.PREDS


# ======================================================================
# 该跑哪些、规矩里的数：从设计原文、登记读
# ======================================================================
class Numbers(NamedTuple):
    up: float                                                       # 抬高：管加不加；0 = 整个关掉
    to: float                                                       # 真的升多少；0 = 只松手
    least: float
    near: float
    wide: float
    let: int
    most: int


def _parts(text=None):
    text = text or DOC.read_text()
    cut = lambda a, b: text[text.index(a): text.index(b, text.index(a))]
    return cut("## 4. 跑什么", "## 5. 怎么算"), cut("## 5. 怎么算", "## 6. 核对"), cut("## 单子里写死的", "## 代码怎么写")


def _one(rule, text):
    """只许有一处，或者几处都一样。"""
    got = set(re.findall(rule, text))
    if len(got) != 1:
        raise ValueError(f"原文里“{rule}”有 {len(got)} 种写法，应为 1")
    return got.pop()


def rules(text=None):
    """→ {支: Numbers}，和剧本的几个数。"""
    run, _, reg = _parts(text)
    f = lambda rule: float(_one(rule, reg))
    up, near, to = f(r"z0 \+ ([\d.]+) ≤ T 的高"), f(r"此刻的高 − z0 ≥ 0\.10 − ([\d.]+)"), f(r"高是 z0 \+ ([\d.]+)，张爪")
    x = Numbers(up, to, f(r"走完时升 ≥ ([\d.]+)：走过了记成真"), near, f(r"开始时 g ≥ ([\d.]+) 就跳过"), int(f(r"的位姿，张爪，走 (\d+) 步")), int(f(r"或者这一段满 (\d+) 步，就走完了")))
    ways = {NOW: x._replace(up=0.0), LEAVE: x, LET_GO: x._replace(to=0.0), HALF: x._replace(to=f(r"离开的目标换成 z0 \+ ([\d.]+)"))}
    return ways, {"pause": int(_one(r"过 (\d+) 步（4 秒）再说", run)), "tail": int(_one(r"最后一句报完成以后再走 (\d+) 步结束", run)), "most": int(_one(r"整局最多 (\d+) 步", run))}


def table(text=None):
    """→ {批: {格: {name, scene, say, judge, free, stop, then, slide, pause}}}，{批: {格: 哪几支}}，{批: 哪几号}。"""
    run, how, reg = _parts(text)
    row = lambda x: [c.strip() for c in x.strip().strip("|").split("|")]
    second = [row(x) for x in run[run.index("### 乙"):].splitlines() if re.match(r"\| [^|]+ \| “", x)]
    keys = re.search(r"乙 \d+～\d+ 号：([\w、]+)（依次是设计表里的六格）", reg).group(1).split("、")
    if len(keys) != len(second):
        raise ValueError(f"乙有 {len(second)} 格，登记里有 {len(keys)} 个名字")
    pause, names = rules(text)[1]["pause"], {"酒瓶": BOTTLE, "碗": BOWL, "盘子": PLATE}
    free = {}
    for part in re.search(r"剧本要动的逐格写死：([^\n]+?)。", how).group(1).split("；"):
        who, what = re.split(r"是", part)
        free |= {k: tuple(names[v] for v in what.split("、")) for k in who.split("、")}
    main = {}
    for key, (name, said, where) in zip(keys, second):
        say = tuple(re.findall(r"“([^”]+)”", said))
        main[key] = {"name": name, "scene": int(where.strip("#")), "say": say, "judge": say, "free": free[name], "stop": "", "then": "", "slide": None, "pause": pause if f"过 {pause} 步" in said else 0}
    a, b = re.search(r"甲的格沿用 R 的名字，0～29 号：(\w+) 的 ([\w、]+) 各 30，([\w、]+) 只有 (\w+)、各 30", reg).groups()[:2], re.search(r"各 30，([\w、]+) 只有 (\w+)、各 30", reg).groups()
    ways = {CHECK: {a[0]: tuple(a[1].split("、")), **{k: (b[1],) for k in b[0].split("、")}}, MAIN: {k: (NOW, LEAVE) for k in keys}}
    extra = re.search(r"(\w+) 另加 (\w+)（只松手）、(\w+)（抬 6 厘米）各 200", reg).groups()
    ways[MAIN][extra[0]] += extra[1:]
    calm = r_stats.table()[0]["calm"]                               # 甲那几格怎么说，是 R 从它的设计原文读的
    first, last = map(int, _one(r"乙 (\d+)～(\d+) 号", reg))
    small = lambda n: SCALE.get(n, n)
    ids = {CHECK: range(small(30)), MAIN: range(first, first + small(last - first + 1))}
    return {CHECK: {k: dict(calm[k], pause=0) for k in ways[CHECK]}, MAIN: main}, ways, ids


def registered(text=None):
    """→ [{path, batch, file, cell, way, instr, episode, old, …}]。old：甲和哪个旧记录比。"""
    cells, ways, ids = table(text)
    return [dict(c, path=f"{b}/steps/{key}_{way}_ep{e:03d}.npz", batch=b, file=f"steps/{key}_{way}_ep{e:03d}.npz", cell=key, way=way, instr=c["scene"], episode=e, old=f"{OLD}/steps/{key}_off_ep{e:03d}.npz" if b == CHECK else None)
            for b, C in cells.items() for key, c in C.items() for way in ways[b][key] for e in ids[b]]


def expected(text=None):
    """登记里写的：甲 chain_2_1 应当有几局会触发，几局先松手，几局直接抬。"""
    return tuple(map(int, re.search(r"应当是 (\d+) 局，其中 (\d+) 局先松手、(\d+) 局直接抬", (text or DOC.read_text())).groups()))


# ======================================================================
# 说什么、什么时候说
# ======================================================================
class Plot(RULES.Plot):
    """报做完以后过 pause 步才说下一句；是 0 就和 R 的一样。"""

    def hear(self, e, s):
        out = super().hear(e, s)
        if e["kind"] == "done" and self.cue == s:
            self.cue = s + self.c["pause"]
        return out


# ======================================================================
# 移位以前的两段，照登记另写
# ======================================================================
LETTING, RISING = -2, -1                                            # 正在走哪一段；0～3 是老四段


class Before:
    """松手、离开。样子同 RULES.Mover：goals[i] 是这一段要去的位姿。"""
    over = False

    def __init__(self, s, p, q, z0, x, shut):
        self.s, self.i, self.took = s, LETTING if shut else RISING, {LETTING: 0, RISING: 0}
        self.goals = {LETTING: (p.copy(), q), RISING: (np.r_[p[:2], z0 + x.to], q)}


def choose(z0, past, z, T, shut, x, ref):
    """开始移位的那一刻：z0 记下的高（没有就是空），z 此刻的高，T 起始区域的高，shut 开口不够。→ (z0, 走过了, 照 ref 该不该触发, 真的离开不离开, 是不是上回正好抬完)。"""
    if past:
        return z0, True, False, False, False
    z0 = z if z0 is None else z0
    if z0 + ref.up <= T:
        return z0, False, False, False, False
    goes = x if x.to else ref                                       # 关着的照退开那支算；只松手的不看升了多少
    if (x.up == 0 or x.to) and z - z0 >= goes.to - goes.near:
        return z0, True, False, False, bool(x.up)
    return z0, False, True, bool(x.up) and (shut or bool(x.to)), False


class Tale(RULES.Story):
    """x：这一支的 Numbers。ref：触发照哪一支算（退开的那支）：关着的也算一遍它会在哪一步触发（first），只用来定两支比到哪里。"""

    def __init__(self, rec, regions, plot, places, x, ref):
        self.x, self.ref = x, ref
        self.z0_, self.past = None, False                           # 记下的高度；走过了没有。关着的也照 ref 记，不写进该记的那几列
        self.extra = {k: [] for k in ("phase", "z0", "known", "past")}
        self.moves, self.first, self.shut = [], None, None          # 每次移位一行；第一次会触发的那次移位从第几行开始；那时开口够不够
        self.gone, self.almost = None, 0                            # 这次离开过：({段: 几步}, 升了多少)；上回正好抬完就被取消的几次
        super().__init__(whole(rec), regions, plot, places)

    # ---------------- 开始移位 ----------------
    def begin(self, text, s):
        n = len(self.checks)
        super().begin(text, s)
        self.gone = None
        if len(self.checks) == n or not self.checks[-1]["outside"]:
            return
        T, z, x, shut = float(self.regions[self.say_]["pos_mean"][2]), float(self.P[s][2]), self.x, bool(self.wide[s] < self.ref.wide)
        self.z0_, self.past, due, leaving, almost = choose(self.z0_, self.past, z, T, shut, x, self.ref)
        self.almost += almost
        if due and self.first is None:
            self.first, self.shut = s, shut
        if leaving:
            self.mover = Before(s, self.P[s], self.Q[s], self.z0_, x, shut)
        elif self.mover is None or self.mover.i > 0:                # 一开始就跳过抬升的
            self.past = True
        if self.mover is not None:
            self.moves.append({"step": s, "text": text, "left": leaving, "z0": self.z0_ if x.up else None, "grip": float(self.wide[s]), "open": 0, "leave": 0, "rise": None, "far": None, "net": None})

    # ---------------- 一步 ----------------
    def write_down(self, stage):
        """这一步的命令已经算出来、还没执行的时候。"""
        on = bool(self.x.up)
        for k, v in (("phase", stage), ("z0", self.z0_ if on and self.z0_ is not None else 0.0), ("known", on and self.z0_ is not None), ("past", on and self.past)):
            self.extra[k].append(v)

    def one(self, s):
        super().one(s)
        if self.rows["phase"][-1] < 0:
            self.rows["phase"][-1] = -1                             # 新加的两段，旧的那一列记 −1

    def outside(self, s):
        self.write_down(0)
        return super().outside(s)

    def inside(self, s, ph, grip):
        if ph == "act":
            self.z0_, self.past = None, False                       # 策略要发这一步
        moving = ph == "reposition"
        before = moving and isinstance(self.mover, Before)
        self.write_down({LETTING: 1, RISING: 2}[self.mover.i] if before else 0)
        if before:
            return self.apart(s)
        if ph == "lift" and self.lifting + 1 >= RULES.UP_STEPS and float(self.P[s][2]) - self.lifts[-1]["z"] >= RULES.LEAST:
            self.past = True                                        # 放完抬手升够了，赶在接下一句以前
        ev = super().inside(s, ph, grip)
        if moving:
            if self.mover is None or self.mover.i > 0:
                self.past = True
            if self.mover is None and self.gone:
                return self.told_of_leaving(s, ev)
        return ev

    def apart(self, s):
        """松手、离开的一步。"""
        m, x = self.mover, self.x
        m.took[m.i] += 1
        off, up, row = float(np.linalg.norm(self.P[s][:2] - self.P[m.s][:2])), None, self.moves[-1]
        done = m.i == LETTING and m.took[LETTING] == x.let and not x.to
        if m.i == RISING:
            z = float(self.P[s][2]) - self.z0_
            if z >= x.to - x.near or m.took[RISING] == x.most:
                up = z
        elif m.took[LETTING] == x.let and x.to:
            m.i = RISING
        row.update(open=m.took[LETTING], leave=m.took[RISING], rise=up, far=max(row["far"] or 0.0, off), net=off)
        if up is not None and up < x.least:
            self.mover, self.picking = None, False
            self.stop(s, -1.0)
            self.lock = {"why": "not_clear", "rise": up}
            return self.back(self.event("handback", self.text, s, self.i, **self.lock), s)
        if up is None and not done:
            return None
        self.gone, w = (m.took, up), RULES.Mover(self.P[s], self.Q[s], self.regions[self.say_])
        self.past = self.past or up is not None or w.over or w.i > 0
        self.mover = w
        if not w.over:
            return None
        r, c = self.regions[self.say_], self.checks[-1]             # 四段当步全跳过
        c.update(repositioned=True, dist_after=float(np.linalg.norm(self.P[s] - np.asarray(r["pos_mean"]))), ang_after_deg=self.angle(r, s), steps=0, phase_steps=dict.fromkeys(("lift", "move_xy", "lower", "rotate"), 0))
        self.mover, self.stall = None, [s]
        return self.told_of_leaving(s, None if self.card else {})

    def told_of_leaving(self, s, ev):
        """离开过的那次移位，报的事多两段几步、升了多少。"""
        (took, up), c = self.gone, self.checks[-1]
        c.update(steps=c["steps"] + sum(took.values()), phase_steps={"open": took[LETTING], "leave": took[RISING], **c["phase_steps"]}, rise=up)
        self.gone = None
        return None if ev is None else self.event("reposition", self.say_, s, **c)


def whole(rec):
    """谓词那一列接上这次的三句；旧记录里没有的，当它从来不成立。"""
    more = rec["leave_pred"] if "leave_pred" in rec else np.zeros((len(rec["follow_pred"]), len(MORE)), bool)
    return dict(rec, follow_pred=np.hstack([rec["follow_pred"], more]))


# ======================================================================
# 核对：每条问题 = (哪一条, 说明)，说明里不带数值
# ======================================================================
NEW = ("leave_phase", "leave_z0", "leave_known", "leave_past", "leave_pred")
MUST = (*hs.STATE_KEYS, "action_cmd", "action_policy", "follow_raw", "follow_chunks", "stage", "phase", "hold", "sampled", "follow_who", "contact_mask", "follow_cap_contact_step", "follow_cap_contact_body")      # 和旧记录至少要比的列
OWN_META = {"git_commit", "git_dirty", "pid", "seconds", "batch", "way", "file"}      # 提交号、进程号、用时不比；批名、支名、文件名本来就不同
HELD_COLS = {"leave_z0", "leave_known", "leave_past"}               # 关着的那支不记，两支之间不比


def story(rec, line, regions, num):
    """→ (Tale, 问题)。"""
    ways, script = num
    try:
        plot = Plot(line, {**r_stats.rules(), **{k: script[k] for k in ("tail", "most")}})
        return Tale(rec, regions, plot, RULES.places(), ways[line["way"]], ways[LEAVE]), []
    except (RULES.Unknown, ValueError) as e:
        return None, [("收尾", str(e))]


def one(rec, line, regions, num, fresh):
    """一局的全部核对，喂的五样、和旧记录比、两支之间除外 → {n, bad, x, b}。遇到不过的接着核。"""
    n, m, T = Counter(), rec["meta"], len(rec["action_cmd"])
    bad = [("长度", y) for y in RULES.lengths(rec, False, True)] + [("长度", k) for k in NEW if k not in rec or len(rec[k]) != T]
    if bad:
        return {"n": n, "bad": bad, "x": None, "b": None}
    x, d = story(rec, line, regions, num)
    if d:
        return {"n": n, "bad": d, "x": None, "b": None}
    bad += RULES.machine(whole(rec), x) + left(rec, x)
    if any(k == "收尾" for k, _ in bad):                            # 走了几步都对不上，后面按步的没法比
        return {"n": n, "bad": bad, "x": None, "b": None}
    bad += [("停和滑", "停住那一步、按停那一步、最后一句做完那一步")] * ((m["picked_from"], m["pressed"], m["ended"]) != (x.plot.f, x.plot.pressed, x.plot.end))
    b = RULES.books(rec, x, RULES.places(), False) | {"text": RULES._texts(x)}
    bad += RULES.ledger(rec, x, b, False)
    d, _ = RULES.slides(rec, line, x, None, None)
    bad += d + RULES.point(rec) + RULES.sound(rec, x) + RULES.truth(rec) + RULES.streams(rec, x, fresh)
    bad += [("摆场景", k) for k, v in {"moved": None, "offset": [0.0, 0.0]}.items() if m["placed"][k] != v] + [("摆场景", "平移 0 的是哪几样")] * (sorted(m["placed"]["beside"]) != sorted(LOOSE[line["scene"]]))
    RULES.count(n, rec, x)
    phase = np.array(x.extra["phase"])
    n.update({"报的事": 1, "手": 1, "超过": 1, "随机流": 1, "随机流 次": len(m["samples"]), "摆场景": 1, "移位 次": len(x.moves), "离开 次": sum(v["left"] for v in x.moves), "正好抬完": x.almost, "松手 步": int((phase == 1).sum()), "往上 步": int((phase == 2).sum()), "老四段 步": int((np.array(x.rows["phase"]) >= 0).sum())})
    return {"n": n, "bad": bad, "x": x, "b": b}


LOOSE = {1: (BOWL,), 2: (BOTTLE,), 9: (BOWL, PLATE), 10: (BOTTLE,), 3: (), 8: ()}      # 开局平移 0 的，另写一份（登记，补的读法第 1 条）


def left(rec, x):
    """z0、走过了、在哪一段，逐步；每次移位那一行 → [(哪一条, 说明)]。"""
    bad = []
    say = lambda ok, what: None if ok else bad.append(("离开", what))
    for k, dtype in (("phase", np.int8), ("z0", np.float64), ("known", bool), ("past", bool)):
        say(same(rec[f"leave_{k}"], np.array(x.extra[k], dtype=dtype)), f"leave_{k} 那一列")
    say(rec["meta"]["moves"] == x.moves, "每次移位那一行")
    return bad


def cut_at(rec, s):
    """第 s 步结清以前（含）的一份：状态到 X[s]，按步的到第 s 步，按次采样的、碰着的、说的也只留到第 s 步。"""
    T, m, S = len(rec["action_cmd"]), rec["meta"], np.array([y["step"] for y in rec["meta"]["samples"]])
    out = {}
    for k, v in rec.items():
        if k == "meta" or k.startswith("contact_"):                 # 接触表列的是整局碰过的刚体，两份不一定一样，另外按名字比
            continue
        if k in hs.STATE_KEYS:
            out[k] = v[:s + 1]
        elif k in hs.WHOLE_KEYS or k == "follow_cap_bodies":
            out[k] = v
        elif k.startswith("follow_cap_contact"):
            out[k] = v[rec["follow_cap_contact_step"] < s]
        elif k in ("follow_hand", "follow_things", "follow_sites", "follow_chunks"):
            out[k] = v[:int((S <= s).sum())]
        elif k in ("follow_slide_step", "follow_slide_before", "follow_slide_after"):
            out[k] = v[rec["follow_slide_step"] <= s]
        elif len(v) == T:
            out[k] = v[:s]
        else:
            raise ValueError(f"{k} 不知道该怎么截")
    out["meta"] = {k: [y for y in m[k] if y["step"] <= s] for k in ("events", "samples", "feeds", "calls")} | {k: m[k] for k in ("seed", "start", "placed")}
    return out


def apart_by(a, b, skip=()):
    """两份记录共有的列里不同的。"""
    return [k for k in sorted(set(a) & set(b) - {"meta", *skip}) if not same(a[k], b[k])]


def as_old(rec, old):
    """和旧记录整局比：共有的列逐位相同，旧记录有的一列不少；记的事也相同 → [(哪一条, 说明)]。"""
    a, b = rec["meta"], old["meta"]
    bad = [k for k in sorted({*MUST, *(set(old) - {"meta"})}) if k not in rec or k not in old or not same(rec[k], old[k])]
    return [("和旧记录逐位相同", y) for y in bad + [f"meta 的 {k}" for k in sorted(set(b) - OWN_META) if k not in a or a[k] != b[k]]]


def front(rec, base, s, rule):
    """和另一份比到开始移位的那一刻：X[0] 到 X[s]、第 1 到 s 步的每一列，和到那时为止报的事、采样 → [(哪一条, 说明)]。"""
    a, b = cut_at(rec, s), cut_at(base, s)
    return [(rule, y) for y in ["contact_mask"] * (hs.contacts(rec, s) != hs.contacts(base, s)) + [k for k in MUST if k != "contact_mask" and (k not in a or k not in b)] + apart_by(a, b, HELD_COLS) + [f"meta 的 {k}" for k in a["meta"] if a["meta"][k] != b["meta"][k]]]


def moved_rows(m):
    return [{k: v for k, v in x.items() if k != "z0"} for x in m["moves"]]


def twins(now, rec, x_now, x):
    """两支之间：开局相同；到第一次会触发的那次移位以前逐位相同；始终没有触发的、只松手那支开口够的，整局相同 → ([(哪一条, 说明)], 比到第几步, 是不是整局)。"""
    bad = [("两支之间", y) for _, y in RULES.twins(now, rec)]
    s, rule = x_now.first, "两支之间"
    if x.first != s or x.shut != x_now.shut:
        bad.append((rule, "会触发的那次移位不在同一步"))
    if s is None or x.x.up and not x.x.to and not x.shut:
        skip = OWN_META | {"moves", "away"}
        p, q = now["meta"], rec["meta"]
        bad += [(rule, k) for k in apart_by(now, rec, HELD_COLS)] + [(rule, f"meta 的 {k}") for k in sorted((set(p) | set(q)) - skip) if p.get(k) != q.get(k)] + [(rule, "移位那几行")] * (moved_rows(p) != moved_rows(q))
        return bad, len(rec["action_cmd"]), True
    return bad + front(rec, now, s, rule), s, False


def should_differ(rec, old, s):
    """甲该动的：第 s + 1 步的命令和旧记录不同 → 不对的。"""
    ok = len(rec["action_cmd"]) > s and len(old["action_cmd"]) > s and not same(rec["action_cmd"][s], old["action_cmd"][s])
    return [] if ok else [("该动的动在该动的那一步", "第一条不同的命令")]


# ======================================================================
# 一局一支
# ======================================================================
KEYS = ("true", "won", "last", "done", "held", "kept", "back", "both", "home", "bump", "tipped", "stand", "steps", "finish", "whole", "lost", "leaves", "parts", "hands", "wait", "drawer")
KEY_SAY = dict(zip(KEYS, ("整串真的成", "每句报完成", "末帧都成立", "每一句报没报完成", "每一句的末帧", "第一句留得住", "手回得来", "两样都有", "后一句本来就在区里", "碰倒别的，末帧", "碰倒别的，途中", "末帧酒瓶还站着", "几步", "怎么结束的", "走完剧本没有", "没退开交还的", "每次离开",
                          "松手、往上、横着走各段", "每次交接", "等着的 80 步", "抽屉拉开多少")))
KINDS = ("差 5 毫米以内", "满步数，升够 5 厘米", "没退开")
PARTS = ("松手", "往上", "老抬升", "横着走")


def touching(rec, body):
    """手（手掌、两指、指垫）碰着这个刚体的是哪几步。记录里的步号从 0 数。"""
    B, C, S = rec["follow_cap_bodies"].tolist(), rec["follow_cap_contact_body"], rec["follow_cap_contact_step"]
    if body not in B:
        return set()
    hand, j = np.array([x.startswith(HAND) for x in B]), B.index(body)
    hit = hand[C[:, 0]] & (C[:, 1] == j) | hand[C[:, 1]] & (C[:, 0] == j)
    return set((S[hit] + 1).tolist())


def swung(rec, a, b):
    """酒瓶从 X[a] 到 X[b]：[它自己那根竖轴转了几度, 挪了几毫米]。竖轴 = 开局时朝上的那根。"""
    i = rec["meta"]["state_objects"].index(BOTTLE)
    Q, O = Rotation.from_quat(rec["state_obj_quat"][[0, a, b], i]), rec["state_obj_pos"][:, i]
    axis = Q[0].inv().apply([0.0, 0.0, 1.0])
    u, v = Q[1].apply(axis), Q[2].apply(axis)
    return [float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), u @ v))), 1000 * float(np.linalg.norm(O[b] - O[a]))]


def fresh_touches(hit, d, e):
    """从没碰变成碰，第 d + 1 到 e 步里几次。"""
    return sum(n in hit and n - 1 not in hit for n in range(d + 1, e + 1))


def arm(rec, line, x):
    """一局一支的一行。"""
    say, T, m = [WHOLE[w] for w in line["say"]], len(rec["action_cmd"]), rec["meta"]
    pred, done = whole(rec)["follow_pred"], {}
    for e in x.events:
        if e["kind"] == "done":
            done.setdefault(e["instruction"], e["step"])
    made, held = [t in done for t in say], [bool(pred[-1, PREDS.index(t)]) for t in say]
    nxt = x.checks[0] if x.checks else None                         # 第一句不查起始区域，第一条就是后一句的
    kept = made[0] and held[0]
    back = bool(made[0] and nxt and nxt["repositioned"] and nxt["dist_after"] < BACK_BY)
    end, ever = RULES.knocked(rec, line["free"])
    bottle = m["state_objects"].index(BOTTLE)
    own, shelf, glass = np.array(x.extra["phase"]), touching(rec, SHELF), touching(rec, GLASS)
    old, leaves, parts, hands = np.array(x.rows["phase"]), [], [], []
    for i, v in enumerate(x.moves):
        a = v["step"]
        upto = next((w["step"] for w in x.moves[i + 1:]), T)
        on = lambda k, a=a, upto=upto: [s for s in range(a + 1, upto + 1) if (own[s - 1] == k + 1 if k < 2 else old[s - 1] == (0, 1)[k - 2])]
        which = next(j for j, c in enumerate(x.checks) if c["step"] == a)
        if v["left"]:
            n = a + v["open"] + v["leave"]
            kind = None if v["rise"] is None else KINDS[2] if v["rise"] < x.x.least else KINDS[0] if v["rise"] >= x.x.to - x.x.near else KINDS[1]
            mm = lambda y: None if y is None else 1000 * y          # 步数满了、没走完的，没有的都空着
            leaves.append([which, kind, v["open"], v["leave"], mm(v["rise"]), mm(v["far"]), mm(v["net"]), float(rec["flat"][a, 4]), None if v["rise"] is None else float(rec["flat"][n, 4])])
        row = []
        for k in range(4):
            s = on(k)
            row.append([len(s), len(glass & set(s)), *swung(rec, s[0] - 1, s[-1])] if s else None)
        parts.append([which, row])
    for j, c in enumerate(x.checks):
        d = done[say[j]]
        v = next((v for v in x.moves if v["step"] == c["step"]), None)
        e = d if v is None else c["step"] + sum(1 for s in range(c["step"] + 1, T + 1) if (own[s - 1] or old[s - 1] >= 0) and s <= next((w["step"] for w in x.moves if w["step"] > v["step"]), T))
        hands.append([j, c["outside"], bool(v and v["left"]), bool(v and v["left"] and v["rise"] is not None and v["rise"] < x.x.least), d in shelf, fresh_touches(shelf, d, e)])
    d = done.get(say[0])
    wait = None
    if line["pause"] and d is not None and d + line["pause"] <= T:
        e = d + line["pause"]
        wait = [d in shelf, fresh_touches(shelf, d, e), len(glass & set(range(d + 1, e + 1))), *swung(rec, d, e)]
    drawer = None
    if say[0] == OPEN_DRAWER and d is not None:
        q, at = -1000 * rec["state_fixture_qpos"][:, 0], pred[:, PREDS.index(OPEN_DRAWER)]
        drawer = [float(q[d]), float(q[-1]), bool(at[d - 1] and not at[-1])]
    return {"true": all(made) and all(held), "won": all(made), "last": all(held), "done": made, "held": held, "kept": kept, "back": back, "both": kept and back, "home": bool(nxt and not nxt["outside"]), "bump": end, "tipped": ever,
            "stand": bool(wt.lean(rec["state_obj_quat"][0, bottle], rec["state_obj_quat"][-1:, bottle])[0] < STAND), "steps": T, "finish": x.finish, "whole": x.finish == "剧本走完", "lost": sum(v[1] == KINDS[2] for v in leaves), "leaves": leaves, "parts": parts, "hands": hands, "wait": wait, "drawer": drawer}


def row_of(line, arms):
    return {"cell": line["cell"], "scene": line["scene"], "episode": line["episode"], "start": line["episode"] % ad.STARTS, "arms": arms}


def steps_of(rows):
    """逐局的每一项，另写的脚本要一个一个对上。"""
    return {f"{r['cell']} {w} {r['episode']}": [a[c] for c in KEYS] for r in rows for w, a in r["arms"].items()}


# ======================================================================
# 判据
# ======================================================================
TOPS, OTHERS = ("top_1", "top_9", "top_8", "pause_1"), ("drawer_8", "rack_1")
ALL = (*TOPS, *OTHERS)
TESTS = {"一": ("true", TOPS), "二": ("kept", TOPS), "三": ("back", TOPS), "四": ("true", OTHERS), "五": ("bump", ALL)}      # 数哪一项，哪几格
TOLD = {"一": "整串真的成", "二": "酒瓶留得住", "三": "手回得来", "四": "别的句子别弄坏：整串真的成", "五": "碰倒别的，只看末帧"}
PAIRS = {"一": 800, "二": 800, "三": 800, "四": 400, "五": 1200}
COUNTED = ("true", "won", "last", "kept", "back", "both", "bump")   # 每格都比的几项
SIDES = {"open − now": (LET_GO, NOW), "half − now": (HALF, NOW), "leave − open": (LEAVE, LET_GO), "leave − half": (LEAVE, HALF)}      # 只描述，只有瓶·碗炉那格


def picks():
    return np.random.default_rng(SEED_DRAW).integers(0, ad.STARTS, (DRAWS, len(SCENES), ad.STARTS))


def spread(cells, pick):
    """cells：[(哪个场景, [(起点, 整数的差)])]，格与格等权 → {diff, lo, hi}：精确分数，百分点。每次重抽，每一格的分子、分母都重新数。"""
    draws = None
    for k, g in cells:
        s, d = np.array([v for v, _ in g]), np.array([v for _, v in g], np.int64)
        by, many = np.zeros(ad.STARTS, np.int64), np.zeros(ad.STARTS, np.int64)
        np.add.at(by, s, d)
        np.add.at(many, s, 1)
        p = pick[:, SCENES.index(k)]
        up, down = by[p].sum(1).tolist(), many[p].sum(1).tolist()
        if 0 in down:
            raise ValueError("有一次重抽，一对都没有抽到")
        mine = [Fraction(a, b) for a, b in zip(up, down)]
        draws = mine if draws is None else [a + b for a, b in zip(draws, mine)]
    draws.sort()
    size = Fraction(100, len(cells))
    return {"diff": sum(Fraction(sum(v for _, v in g), len(g)) for _, g in cells) * size, "lo": wt.at_share(draws, wt.ENDS[0]) * size, "hi": wt.at_share(draws, wt.ENDS[1]) * size}


def pairs(rows, cell, key, a=LEAVE, b=NOW):
    return [(r["start"], int(r["arms"][a][key]), int(r["arms"][b][key])) for r in rows if r["cell"] == cell]


def contrast(rows, cells, pick, key, a=LEAVE, b=NOW):
    """a − b，格与格等权 → {n, a, b, lost, won, diff, lo, hi, each: {格: …加 p、flip}}。lost：b 成、a 没成的。"""
    where = {r["cell"]: r["scene"] for r in rows}
    G = {c: pairs(rows, c, key, a, b) for c in cells}
    tally = lambda g: {"n": len(g), "a": sum(x for _, x, _ in g), "b": sum(y for *_, y in g), "lost": sum(x < y for _, x, y in g), "won": sum(x > y for _, x, y in g)}
    d = lambda g: [(s, x - y) for s, x, y in g]
    each = {c: tally(g) | spread([(where[c], d(g))], pick) | {"p": mcnemar_exact(tally(g)["won"], tally(g)["lost"]), "flip": wt.flip(d(g))} for c, g in G.items()}
    return {**{y: sum(v[y] for v in each.values()) for y in ("n", "a", "b", "lost", "won")}, **spread([(where[c], d(g)) for c, g in G.items()], pick), "each": each}


def passes(c, i):
    """正好碰线算没过。"""
    end, most = LINE[i]
    return bool(c[end] < most if end == "hi" else c[end] > most)


def tests(rows, pick):
    C = {i: contrast(rows, cells, pick, key) for i, (key, cells) in TESTS.items()}
    return C, {i: passes(C[i], i) for i in TESTS}


# ======================================================================
# 只描述的
# ======================================================================
def mid(v):
    """中位、最小、最大；一个都没有的是空。"""
    v = [x for x in v if x is not None]
    return {"n": len(v), "中位": float(np.median(v)) if v else None, "最小": float(min(v)) if v else None, "最大": float(max(v)) if v else None}


def describe(rows):
    """{格: {支: {…}}}。交接从 1 数：第 1 次是第一句到第二句。"""
    out = {}
    for c in ALL:
        mine = [r for r in rows if r["cell"] == c]
        D = {}
        for w in mine[0]["arms"]:
            A = [r["arms"][w] for r in mine]
            short = [a for a in A if not a["whole"]]
            y = {"n": len(A), **{KEY_SAY[k]: sum(a[k] for a in A) for k in (*COUNTED, "tipped", "stand", "home", "whole", "lost")}, "步数": mid([a["steps"] for a in A]), "提前结束": mid([a["steps"] for a in short]), "怎么结束": dict(sorted(Counter(a["finish"] for a in A).items()))}
            for i in range(len(A[0]["done"])):
                y[f"第 {i + 1} 句"] = {"报完成": sum(a["done"][i] for a in A), "末帧成立": sum(a["held"][i] for a in A)}
            for j in range(len(A[0]["done"]) - 1):
                hands, leaves = [h for a in A for h in a["hands"] if h[0] == j], [v for a in A for v in a["leaves"] if v[0] == j]
                clear, stuck = [v for v in leaves if v[1] != KINDS[2]], [v for v in leaves if v[1] == KINDS[2]]
                z = {"报完成": len(hands), "在区外": sum(h[1] for h in hands), "离开": sum(h[2] for h in hands), "交还": sum(h[3] for h in hands), "报完成那一步手碰着上层抽屉": sum(h[4] for h in hands), "以后新碰 次": sum(h[5] for h in hands), "以后新碰 局": sum(h[5] > 0 for h in hands)}
                z |= {k: sum(v[1] == k for v in leaves) for k in KINDS} | {"松手 局": sum(v[2] > 0 for v in leaves), "松手 步": mid([v[2] for v in leaves if v[2]]), "往上 步": mid([v[3] for v in leaves if v[3]])}
                for name, g in (("", clear), ("没退开的 ", stuck)):
                    z |= {f"{name}{k}": mid([v[i] for v in g]) for i, k in ((4, "升"), (5, "最远偏"), (6, "净移"), (7, "关节 4 离开前"), (8, "关节 4 离开后"))}
                for k, part in enumerate(PARTS):
                    g = [p[1][k] for a in A for p in a["parts"] if p[0] == j and p[1][k]]
                    z[part] = {"局": len(g), "步": mid([v[0] for v in g]), "碰酒瓶 步": sum(v[1] for v in g), "碰酒瓶 局": sum(v[1] > 0 for v in g), "歪": mid([v[2] for v in g]), "挪": mid([v[3] for v in g])}
                y[f"第 {j + 1} 次交接"] = z
            waits, shelf = [a["wait"] for a in A if a["wait"]], [a["drawer"] for a in A if a["drawer"]]
            if any(a["wait"] for a in A):
                y["等着的 80 步"] = {"局": len(waits), "报完成那一步手碰着上层抽屉": sum(v[0] for v in waits), "新碰 次": sum(v[1] for v in waits), "碰酒瓶 步": sum(v[2] for v in waits), "碰酒瓶 局": sum(v[2] > 0 for v in waits), "歪": mid([v[3] for v in waits]), "挪": mid([v[4] for v in waits])}
            if shelf:
                y["上层抽屉"] = {"局": len(shelf), "报完成时拉开": mid([v[0] for v in shelf]), "末帧拉开": mid([v[1] for v in shelf]), "又不算开着了": sum(v[2] for v in shelf)}
            D[w] = y
        both = [(r["arms"][LEAVE], r["arms"][NOW]) for r in mine]
        D["多花几步"] = mid([a["steps"] - b["steps"] for a, b in both if a["whole"] and b["whole"]])
        out[c] = D
    return out


def report(rows):
    pick = picks()
    C, ok = tests(rows, pick)
    each = {KEY_SAY[k]: {y: v for y, v in contrast(rows, ALL, pick, k).items() if y == "each"}["each"] for k in COUNTED}
    sides = {s: {KEY_SAY[k]: {y: v for y, v in contrast(rows, ("top_1",), pick, k, a, b).items() if y != "each"} | {y: v for y, v in contrast(rows, ("top_1",), pick, k, a, b)["each"]["top_1"].items() if y in ("p", "flip")} for k in COUNTED} for s, (a, b) in SIDES.items()}
    halt = sorted(c for c in ALL if each[KEY_SAY["true"]][c]["diff"] <= STOP_LINE)
    return {"tests": C, "ok": ok, "halt": halt, "each": each, "sides": sides, "cells": describe(rows)}


# ======================================================================
# 预测、怎么读
# ======================================================================
BETS = {"Claude": {"一": (True, 28, 50), "二": (True, 20, 40), "三": (True, 12, 42), "四": (True, -2.5, 5), "五": (True, -12, -2), "六": (None, 0, 10), "七": (None, 3, 15)},
        "Astra": {"一": (True, 18, 37), "二": (True, 23, 41), "三": (True, 13, 32), "四": (False, -8, 1), "五": (True, -10, -2.5), "六": (None, 2, 12), "七": (None, 2, 12)}}      # (过不过, 差从几到几)；六：只松手比现在多几，七：抬 6 厘米比退开少几，都是酒瓶留得住


def predictions(R):
    """→ [(谁, 第几条, 怎么说的, 实际, 对不对)]。按点估计判，“之间”含两端。"""
    out = []
    kept = lambda s: R["sides"][s][KEY_SAY["kept"]]["diff"]
    for who, bets in BETS.items():
        for n, (i, (want, a, b)) in enumerate(bets.items(), 1):
            if want is None:
                diff, say = (kept("open − now"), f"“只松手”那支，酒瓶留得住比现在多 {a:g}～{b:g}") if i == "六" else (kept("leave − half"), f"“抬 6 厘米”那支，酒瓶留得住比退开少 {a:g}～{b:g}")
                got, good = f"{float(diff):+.2f}", True
            else:
                diff, say = R["tests"][i]["diff"], f"第{i}条{'过' if want else '没过'}，差在 {a:+g}～{b:+g}"
                got, good = f"{'过' if R['ok'][i] else '没过'}，{float(diff):+.2f}", R["ok"][i] == want
            out.append((who, n, say, got, bool(good and Fraction(str(a)) <= diff <= Fraction(str(b)))))
    return out


def reading(R):
    """照设计第 7 节怎么读 → [[看到什么, 怎么读]]。"""
    ok, out = R["ok"], []
    if all(ok.values()):
        out.append(["五条都过，没碰停点", "在这几串里管用。提议给新入口打开，由 Jingqi 定；没有试过的交接（比如开完上层抽屉就去开炉子）一起写给 Jingqi"] if not R["halt"] else ["五条都过，碰了停点", f"先不提议，查清楚再说：{'、'.join(NAME[c] for c in R['halt'])}"])
    if not ok["一"]:
        out.append(["一没过", "先看同一局里酒瓶留住、手也回来的有没有一起变多，再看后一句自己做没做成，不先怪哪一头"])
    if ok["二"] and not ok["三"]:
        out.append(["二过、三没过", "末帧酒瓶还在柜顶的，证实多了 10 个点以上；手回得来，这次证据不够。写清楚，不接着调高度"])
    if ok["三"] and not ok["二"]:
        out.append(["三过、二没过", "手回得来，证实了；酒瓶还在柜顶的，没证实多 10 个点以上。歪没歪另看姿态，看是松手、往上、横着走哪一段里动的"])
    if not ok["四"]:
        out.append(["第四条没过", "两格合起来没证明不弄坏别的，不打开。哪一格、哪次交接，只当描述"])
    if not ok["五"]:
        out.append(["第五条没过", "没证明不多碰倒，不打开"])
    c = R["sides"]["leave − open"][KEY_SAY["kept"]]
    if c["lo"] <= 0 <= c["hi"]:
        out.append(["“只松手”和“退开”差不多（酒瓶留得住，区间跨着 0）", "只说没看出差别，不说一样好，也不说几何算错了"])
    return out


def numbers(R):
    """报表里的数，摊平成 {名字: 数}：另写的脚本从原始记录重算，要全都对得上。"""
    out = {}

    def put(head, v):
        for k, x in v.items():
            put(f"{head} {k}", x) if isinstance(x, dict) else out.__setitem__(f"{head} {k}", x)
    put("S", {k: v for k, v in R.items() if k != "halt"})
    return wt.tame(out | {"S halt": R["halt"], **{f"预测 {w} {n}": right for w, n, *_, right in predictions(R)}})


# ======================================================================
# 报表
# ======================================================================
NAME = {"top_1": "瓶·碗炉", "top_9": "瓶·碗盘", "top_8": "瓶·开炉", "pause_1": "瓶·等·碗炉", "drawer_8": "抽屉·碗·开炉", "rack_1": "酒架·碗炉"}
WAY = {NOW: "现在", LEAVE: "退开", LET_GO: "只松手", HALF: "抬 6 厘米"}
pc = lambda v, f="+.1f": "—" if v is None else format(float(v), f)
span = lambda v, f=".1f": "—" if not v["n"] else f"{pc(v['中位'], f)}（{pc(v['最小'], f)}～{pc(v['最大'], f)}）"


def verdict(R, i):
    c, (end, most) = R["tests"][i], LINE[i]
    return [f"{i}、{TOLD[i]}", f"{len(c['each'])} 格 {c['n']:,} 对", f"{c['a']:,} / {c['b']:,}", pc(c["diff"], "+.2f"), f"{pc(c['lo'], '+.2f')}～{pc(c['hi'], '+.2f')}", f"{'下' if end == 'lo' else '上'}界 {'>' if end == 'lo' else '<'} {most:+d}", "**过**" if R["ok"][i] else "**没过**"]


def lines(R):
    out, D = [], R["cells"]
    add = lambda *v: out.extend([*v, ""])
    arms = [(c, w) for c in ALL for w in D[c] if w in WAY]
    who = lambda c, w: [NAME[c], WAY[w]]
    add("## 五条判据", "退开 − 现在，百分点，格与格等权；95% 区间按 50 个起点整簇重抽一万次。碰线算没过。")
    add(*hs.table(["", "几格几对", "退开 / 现在", "差", "95% 区间", "线", "过没过"], [verdict(R, i) for i in TESTS]))
    add(f"五条{'都过' if all(R['ok'].values()) else '没有都过：' + '、'.join(i for i, v in R['ok'].items() if not v) + '没过'}。工程停点（哪一格的整串真的成，退开低 8 个百分点或者更多）：{'碰了：' + '、'.join(NAME[c] for c in R['halt']) if R['halt'] else '没有碰到'}。")
    add("## 做成：每一格、每一支", "整串真的成 = 每一句都报完成，而且末帧每一句的谓词都还成立。后两列各看一半。")
    add(*hs.table(["格", "支", "整串真的成", "每句报完成", "末帧都成立", "第一句留得住", "手回得来", "留住、也回来的", "后一句本来就在区里"], [[*who(c, w), *(f"{v[KEY_SAY[k]]}/{v['n']}" for k in ("true", "won", "last", "kept", "back", "both")), v[KEY_SAY["home"]]] for c, w in arms for v in [D[c][w]]]))
    for k in COUNTED:
        add(f"### {KEY_SAY[k]}：退开 − 现在，每一格", "丢 = 现在成、退开没成；救 = 反过来。McNemar 精确检验、按起点整簇翻符号都没有校正，只当描述。" if k == "true" else "")
        add(*hs.table(["格", "退开", "现在", "差", "95% 区间", "丢", "救", "McNemar", "翻符号"], [[NAME[c], v["a"], v["b"], pc(v["diff"]), f"{pc(v['lo'])}～{pc(v['hi'])}", v["lost"], v["won"], pc(v["p"], ".4f"), pc(v["flip"], ".4f")] for c, v in R["each"][KEY_SAY[k]].items()]))
    add("## “只松手”“抬 6 厘米”：瓶·碗炉那 200 对，只描述", *hs.table(["谁减谁", "看哪一项", "前 / 后", "差", "95% 区间", "丢", "救", "McNemar", "翻符号"], [[" − ".join(WAY[w] for w in SIDES[s]), k, f"{v['a']}/{v['b']}", pc(v["diff"]), f"{pc(v['lo'])}～{pc(v['hi'])}", v["lost"], v["won"], pc(v["p"], ".4f"), pc(v["flip"], ".4f")] for s, V in R["sides"].items() for k, v in V.items()]))
    add("## 各句做成多少", *hs.table(["格", "支", "每一句：报完成，末帧还成立"], [[*who(c, w), "；".join(f"{k}：{x['报完成']}，{x['末帧成立']}" for k, x in D[c][w].items() if re.fullmatch(r"第 \d+ 句", k))] for c, w in arms]))
    add("## 几步，提前结束的", *hs.table(["格", "支", "步数，中位（最小～最大）", "走完剧本", "提前结束", "在第几步", "怎么结束的"], [[*who(c, w), span(v["步数"]), v[KEY_SAY["whole"]], v["提前结束"]["n"], span(v["提前结束"]), "；".join(f"{k} {n}" for k, n in v["怎么结束"].items())] for c, w in arms for v in [D[c][w]]]))
    add(*hs.table(["格", "两支都走完的几对", "退开多花几步，中位（最小～最大）"], [[NAME[c], D[c]["多花几步"]["n"], span(D[c]["多花几步"], "+.1f")] for c in ALL]))
    add("## 碰倒别的，酒瓶还站不站着", *hs.table(["格", "支", "碰倒 末帧", "碰倒 途中", "末帧酒瓶还站着（歪不到 30 度）"], [[*who(c, w), v[KEY_SAY["bump"]], v[KEY_SAY["tipped"]], v[KEY_SAY["stand"]]] for c, w in arms for v in [D[c][w]]]))
    hand = [(c, w, j, v) for c, w in arms for j, v in D[c][w].items() if j.endswith("次交接")]
    add("## 每次交接：离开", "松手、往上几步，升、偏、移是毫米，关节 4 是弧度；都是中位（最小～最大）。没退开的单独列在后面那张表。")
    add(*hs.table(["格", "支", "哪次", "报完成", "在区外", "离开", "交还", *KINDS, "松手几局", "往上几步", "升", "最远偏", "净移", "关节 4 离开前", "关节 4 离开后"], [[*who(c, w), j, v["报完成"], v["在区外"], v["离开"], v["交还"], *(v[k] for k in KINDS), v["松手 局"], span(v["往上 步"]), span(v["升"]), span(v["最远偏"]), span(v["净移"]), span(v["关节 4 离开前"], ".3f"), span(v["关节 4 离开后"], ".3f")] for c, w, j, v in hand if w != NOW]))
    stuck = [(c, w, j, v) for c, w, j, v in hand if v[KINDS[2]]]
    add(*(["没退开的：", "", *hs.table(["格", "支", "哪次", "几局", "升", "最远偏", "净移", "关节 4 离开前", "交还那一步"], [[*who(c, w), j, v[KINDS[2]], span(v["没退开的 升"]), span(v["没退开的 最远偏"]), span(v["没退开的 净移"]), span(v["没退开的 关节 4 离开前"], ".3f"), span(v["没退开的 关节 4 离开后"], ".3f")] for c, w, j, v in stuck])] if stuck else ["没有一局没退开。"]))
    add("## 松手、往上、横着走：手碰酒瓶几步，酒瓶歪几度、挪几毫米", "都是这一段末和这一段开头比。两支同样的头几步在做不同的事，不直接比。老抬升是老四段自己的那一段。")
    add(*hs.table(["格", "支", "哪次", "哪段", "几局", "几步", "碰着酒瓶 局/步", "歪", "挪"], [[*who(c, w), j, k, x["局"], span(x["步"]), f"{x['碰酒瓶 局']}/{x['碰酒瓶 步']}", span(x["歪"]), span(x["挪"])] for c, w, j, v in hand for k in PARTS for x in [v[k]] if x["局"]]))
    add("## 手碰上层抽屉", "从报完成那一步数到后一句的移位走完，或者交还；后一句不移位的只看报完成那一步。只说碰着上层抽屉，不说碰着哪一块。")
    add(*hs.table(["格", "支", "哪次", "报完成", "那一步碰着", "以后新碰 局/次"], [[*who(c, w), j, v["报完成"], v["报完成那一步手碰着上层抽屉"], f"{v['以后新碰 局']}/{v['以后新碰 次']}"] for c, w, j, v in hand]))
    add("抽屉·碗·开炉，上层抽屉：", *hs.table(["支", "几局", "报完成时拉开，毫米", "末帧拉开", "报完成时开着、末帧不算开着了"], [[WAY[w], v["局"], span(v["报完成时拉开"]), span(v["末帧拉开"]), v["又不算开着了"]] for w in (NOW, LEAVE) for v in [D["drawer_8"][w].get("上层抽屉")] if v]))
    add("瓶·等·碗炉，等着的 80 步：", *hs.table(["支", "几局", "报完成那一步碰着上层抽屉", "新碰", "碰着酒瓶 局/步", "酒瓶歪", "酒瓶挪"], [[WAY[w], v["局"], v["报完成那一步手碰着上层抽屉"], v["新碰 次"], f"{v['碰酒瓶 局']}/{v['碰酒瓶 步']}", span(v["歪"]), span(v["挪"])] for w in (NOW, LEAVE) for v in [D["pause_1"][w].get("等着的 80 步")] if v]))
    add("## 预测", "按点估计判，“之间”含两端，连着写的都对才算。", *hs.table(["谁", "第几条", "怎么猜的", "实际", "对不对"], [[w, n, say_, got, "对" if right else "不对"] for w, n, say_, got, right in predictions(R)]))
    add("## 照第 7 节怎么读", *hs.table(["看到什么", "怎么读，下一步"], reading(R)))
    return out


if __name__ == "__main__":
    from cerebel.evaluation import leave_synth
    leave_synth.main()
