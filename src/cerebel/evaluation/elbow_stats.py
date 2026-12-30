"""看一眼肘（T）的核对、数法、判据、岔口表、预测、报表（设计见 docs/gen2/elbow.md 第 4～9 节和登记）。离线读逐步记录，不载入中间层；转动用 scipy，为了和正式的逐位相同。

和跑批那边分开写的，都不从 elbow_design、elbow、elbow_flow、slack、runtime 取：
registered  该跑哪些：从这份设计原文和登记读；格子的细节（要动的是哪样、等几步）照 S 登记的（leave_stats.table）
rules       退开的数照 S 的登记（leave_stats.rules），那一眼的高、线、−0.467 从这份登记读
Tale        S 核对用的那台状态机（leave_stats.Tale），往上那一段照这份登记另写：哪一步第一次升够、那一刻的余量（从同一行仿真状态的关节 4 算，不看记下来的两列）、选了什么、为什么走完
            每一支都推一遍它在哪一步第一次升够（eye_looks），退开那支也推：几支之间比到哪里、岔口在哪，都靠它
one         一局的全部核对；bare 去掉新加的，才好和 S 的旧记录比；ways 几支之间：依次看每一眼选得一不一样，一样就接着逐位比
arm         一局一支的一行；fork 一个岔口一行；tests 七条；propose 提议哪一支；report、predictions、reading、lines
时间照 S：环境步从 1 数，按步的数组第 s 步在第 s − 1 行，状态的第 s 行是第 s 步执行之后（X[s]），第 0 行是起始。
"""
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import numpy as np

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import leave_stats as st
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation.inflow_stats import BOTTLE

RULES = st.RULES
DOC = Path(__file__).resolve().parents[3] / "docs/gen2/elbow.md"
OLD = "runs/gen2_leave/main"                                        # S 的旧记录
CHECK, MAIN = "check", "main"
NOW, LEAVE, EARLY, LOOK, BLIND = "now", "leave", "early", "look", "blind"
ARMS = (NOW, LEAVE, EARLY, LOOK)
SCALE = {}                                                          # 缩小的假批次才用：{设计里的个数: 缩小以后的}
SEED_DRAW, DRAWS = 20271231, 10_000
LINE = {"一": ("lo", 10), "二": ("lo", 10), "三": ("lo", 10), "四": ("lo", -5), "五": ("hi", 2), "六": ("lo", 5), "七": ("lo", 5)}      # 哪一头、哪条线，百分点
STOP_LINE = -8
EDGES = (0.0, 0.1, 0.2, 0.3)                                        # 余量分档，左闭右开
BINS = ("小于 0", "0～0.1", "0.1～0.2", "0.2～0.3", "0.3 以上")
SPARE, RISEN, NEAR, FULL, STUCK = "spare", "risen", "near", "steps", "stuck"
WHY = {SPARE: "看了够", RISEN: "够 8 就走", NEAR: "差 5 毫米以内", FULL: "满 30 步", STUCK: "没退开"}      # 往上那一段为什么走完
FIFTH = 5                                                           # 横着走第几步看肘在哪一侧
same = hs.same


# ======================================================================
# 该跑哪些、规矩里的数：从设计原文、登记读
# ======================================================================
class Sight(NamedTuple):
    at: float | None                                                # 第一次升到多少时看；空 = 不看
    need: float | None                                              # 余量不小于多少才走；空 = 不管余量
    readable: bool                                                  # 机器人那边标不标读得到


class Num(NamedTuple):
    ways: dict                                                      # {支: S 的 Numbers}
    eyes: dict                                                      # {支: Sight}
    script: dict
    at: float                                                       # 每一支都推第一次升到这么高是哪一步
    far: float                                                      # 余量 = far − 关节 4


def _parts(text=None):
    text = text or DOC.read_text()
    cut = lambda a, b: text[text.index(a): text.index(b, text.index(a))]
    return cut("## 4. 跑什么", "## 5. 怎么算"), cut("## 单子里写死的", "## 代码怎么写"), cut("## 核对的规矩", "## 顺序和停止条件")


def rules(text=None, base=None):
    """text：这份专题；base：S 的专题（退开的数在那里）。"""
    _, reg, _ = _parts(text)
    f = lambda rule: float(st._one(rule, reg))
    at, need, far = f(r"这次离开里第一次升 ≥ ([\d.]+)，就在这一步把这一眼用掉"), f(r"是有限的数，而且 ≥ ([\d.]+)，才算够"), -f(r"arm_slack = −([\d.]+) − 关节 4")
    ways, script = st.rules(base)
    eyes = {NOW: Sight(None, None, True), LEAVE: Sight(None, None, True), EARLY: Sight(at, None, True), LOOK: Sight(at, need, True), BLIND: Sight(at, need, False)}
    return Num({w: ways[st.NOW if w == NOW else st.LEAVE] for w in eyes}, eyes, script, at, far)


def table(text=None):
    """→ {格: S 那一格的写法}。这份设计第 4 节的六格和 S 的要一字不差；名字的次序从登记读。"""
    run, reg, _ = _parts(text)
    row = lambda x: [c.strip() for c in x.strip().strip("|").split("|")]
    mine = [row(x) for x in run[run.index("### 乙"):].splitlines() if re.match(r"\| [^|]+ \| “", x)]
    keys, old = re.search(r"乙：([\w、]+) 六格", reg).group(1).split("、"), st.table()[0][st.MAIN]
    if len(mine) != len(keys) or any((name, tuple(re.findall(r"“([^”]+)”", said)), int(where.strip("#"))) != (old[k]["name"], old[k]["say"], old[k]["scene"]) for k, (name, said, where) in zip(keys, mine)):
        raise ValueError("六格和 S 的不一样")
    return {k: old[k] for k in keys}


def registered(text=None):
    """→ [{path, batch, file, cell, way, instr, episode, seed, old, …}]。old：甲和哪个旧记录比。"""
    _, reg, _ = _parts(text)
    cells, small = table(text), lambda n: SCALE.get(n, n)
    key, ways, a, b, each = re.search(r"甲：(\w+) 的 ([\w、]+)，(\d+)～(\d+) 号各 (\d+)，", reg).groups()
    twice, way, ids = re.search(r"；(\w+) 的 (\w+)，([\d、]+) 号，7；", reg).groups()
    many, first, last = re.search(r"六格，now、leave、early、look 各 (\d+)，编号 (\d+)～(\d+)", reg).groups()
    if (int(b) - int(a) + 1, int(last) - int(first) + 1) != (int(each), int(many)):
        raise ValueError("登记里的编号和个数对不上")
    seeds = {CHECK: int(re.search(r"种子照 S（(\d+) \+ 1000 × 场景 \+ 编号）", reg)[1]), MAIN: int(re.search(r"，种子 (\d+) \+ 1000 × 场景 \+ 编号", reg)[1])}
    ids = [int(v) for v in ids.split("、")]
    X = [(CHECK, key, w, e) for w in ways.split("、") for e in range(int(a), int(a) + small(int(each)))] + [(CHECK, twice, way, e) for e in ids[:small(len(ids))]]
    X += [(MAIN, c, w, e) for c in cells for w in ARMS for e in range(int(first), int(first) + small(int(many)))]
    out = []
    for batch, c, w, e in X:
        file, k = f"steps/{c}_{w}_ep{e:03d}.npz", cells[c]["scene"]
        out.append(dict(cells[c], path=f"{batch}/{file}", batch=batch, file=file, cell=c, way=w, instr=k, episode=e, seed=seeds[batch] + 1000 * k + e, old=f"{OLD}/steps/{c}_{NOW if w == NOW else LEAVE}_ep{e:03d}.npz" if batch == CHECK else None))
    return out


def expected(text=None):
    """登记里写的甲：→ (没离开的几号, 那一眼不够的几号, 够的几局)。"""
    _, _, how = _parts(text)
    a, b, n = re.search(r"look：([\d、]+) 没离开，([\d、]+) 那一眼不够，这 \d+ 局整局同 S 的 leave；另 (\d+) 局", how).groups()
    ids = lambda v: {int(x) for x in v.split("、")}
    return ids(a), ids(b), int(n)


# ======================================================================
# 往上那一段，照登记另写
# ======================================================================
class Tale(st.Tale):
    """sight：这一支的 Sight。at：每一支都推第一次升到这么高的那一步。余量从仿真状态的关节 4 算。"""

    def __init__(self, rec, regions, plot, places, way, num):
        self.eye_way, self.eye_sight, self.eye_at = way, num.eyes[way], num.at
        self.eye_slack = num.far - rec["flat"][:, 4]
        self.eye_looks, self.eye_row = [], None                     # 每次离开第一次升够的那一刻一行；这次离开的那一行
        super().__init__(rec, regions, plot, places, num.ways[way], num.ways[LEAVE])

    def begin(self, text, s):
        n = len(self.moves)
        super().begin(text, s)
        if len(self.moves) > n:
            self.moves[-1].update(why=None, glance=None)
            self.eye_row = None

    def eye_first(self, s, z, own):
        """这次离开第一次升够：该不该走 → 走不走。own：S 自己在这一步走不走完。"""
        y, m = self.eye_sight, float(self.eye_slack[s])
        go = y.at is not None and (y.need is None or bool(y.readable and np.isfinite(m) and m >= y.need))
        self.eye_row = {"move": len(self.moves) - 1, "start": self.mover.s, "step": s, "nth": self.mover.took[st.RISING], "rise": z, "slack": m, "go": go, "went": go and own is None, "by_s": own is not None}
        self.eye_looks.append(self.eye_row)
        if y.at is not None:
            self.moves[-1]["glance"] = {"step": s, "rise": z, "slack": None if y.need is None else m, "ok": None if y.need is None else y.readable, "go": go}
        return self.eye_row["went"]

    def apart(self, s):
        """松手、离开的一步。"""
        m, x, row, z, why = self.mover, self.x, self.moves[-1], None, None
        m.took[m.i] += 1
        off = float(np.linalg.norm(self.P[s][:2] - self.P[m.s][:2]))
        if m.i == st.RISING:
            z = float(self.P[s][2]) - self.z0_
            own = NEAR if z >= x.to - x.near else FULL if m.took[st.RISING] == x.most else None
            if self.eye_row is None and z >= self.eye_at and self.eye_first(s, z, own):
                why = RISEN if self.eye_sight.need is None else SPARE
            else:
                why = STUCK if own and z < x.least else own
        elif m.took[st.LETTING] == x.let:
            m.i = st.RISING
        row.update(open=m.took[st.LETTING], leave=m.took[st.RISING], rise=z if why else None, far=max(row["far"] or 0.0, off), net=off, why=why)
        if why is None:
            return None
        if why == STUCK:
            self.mover, self.picking = None, False
            self.stop(s, -1.0)
            self.lock = {"why": "not_clear", "rise": z}
            return self.back(self.event("handback", self.text, s, self.i, **self.lock), s)
        self.gone, self.past, w = (m.took, z), True, RULES.Mover(self.P[s], self.Q[s], self.regions[self.say_])
        self.mover = w
        if not w.over:
            return None
        r, c = self.regions[self.say_], self.checks[-1]             # 四段当步全跳过
        c.update(repositioned=True, dist_after=float(np.linalg.norm(self.P[s] - np.asarray(r["pos_mean"]))), ang_after_deg=self.angle(r, s), steps=0, phase_steps=dict.fromkeys(("lift", "move_xy", "lower", "rotate"), 0))
        self.mover, self.stall = None, [s]
        return self.told_of_leaving(s, None if self.card else {})

    def told_of_leaving(self, s, ev):
        g = self.moves[-1]["glance"]
        if g is not None:
            self.checks[-1]["glance"] = dict(g)
        return super().told_of_leaving(s, ev)


# ======================================================================
# 核对：每条问题 = (哪一条, 说明)，说明里不带数值
# ======================================================================
ROWS, READS = ("state_arm_slack", "state_arm_slack_ok"), "elbow_reads"      # 新加的列：T + 1 行的两样，T 行的一样
NEW = (*st.NEW, READS)
OWN_META = st.OWN_META | {"look"}                                   # 这一支的数，另核


def story(rec, line, regions, num):
    """→ (Tale, 问题)。"""
    try:
        plot = st.Plot(line, {**st.r_stats.rules(), **{k: num.script[k] for k in ("tail", "most")}})
        return Tale(rec, regions, plot, RULES.places(), line["way"], num), []
    except (RULES.Unknown, ValueError) as e:
        return None, [("收尾", str(e))]


def one(rec, line, regions, num, fresh):
    """一局的全部核对，喂的五样、和旧记录比、几支之间除外 → {n, bad, x, b}。遇到不过的接着核。"""
    n, m, T = Counter(), rec["meta"], len(rec["action_cmd"])
    bad = [("长度", y) for y in RULES.lengths(rec, False, True)] + [("长度", k) for k in NEW if k not in rec or len(rec[k]) != T] + [("长度", k) for k in ROWS if k not in rec or len(rec[k]) != T + 1]
    x, d = (None, []) if bad else story(rec, line, regions, num)
    if bad or d:
        return {"n": n, "bad": bad + d, "x": None, "b": None}
    bad += RULES.machine(st.whole(rec), x) + left(rec, x) + elbow(rec, x)
    if any(k == "收尾" for k, _ in bad):                            # 走了几步都对不上，后面按步的没法比
        return {"n": n, "bad": bad, "x": None, "b": None}
    bad += [("停和滑", "停住那一步、按停那一步、最后一句做完那一步")] * ((m["picked_from"], m["pressed"], m["ended"]) != (x.plot.f, x.plot.pressed, x.plot.end))
    b = RULES.books(rec, x, RULES.places(), False) | {"text": RULES._texts(x)}
    bad += RULES.ledger(rec, x, b, False)
    d, _ = RULES.slides(rec, line, x, None, None)
    bad += d + RULES.point(rec) + RULES.sound(rec, x) + RULES.truth(rec) + RULES.streams(rec, x, fresh)
    bad += [("摆场景", k) for k, v in {"moved": None, "offset": [0.0, 0.0]}.items() if m["placed"][k] != v] + [("摆场景", "平移 0 的是哪几样")] * (sorted(m["placed"]["beside"]) != sorted(st.LOOSE[line["scene"]]))
    RULES.count(n, rec, x)
    phase = np.array(x.extra["phase"])
    n.update({"报的事": 1, "手": 1, "超过": 1, "随机流": 1, "随机流 次": len(m["samples"]), "摆场景": 1, "移位 次": len(x.moves), "离开 次": sum(v["left"] for v in x.moves), "正好抬完": x.almost, "松手 步": int((phase == 1).sum()), "往上 步": int((phase == 2).sum()), "老四段 步": int((np.array(x.rows["phase"]) >= 0).sum()),
              "余量 行": T + 1, "读数 步": T, "看了 次": sum(v["glance"] is not None for v in x.moves), "看过、没走完": sum(v["glance"] is not None and not whole_move(x, v) for v in x.moves)})
    return {"n": n, "bad": bad, "x": x, "b": b}


def whole_move(x, v):
    """这次移位走完了没有。"""
    return any(c["step"] == v["step"] and c["repositioned"] for c in x.checks)


def left(rec, x):
    """z0、走过了、在哪一段，逐步；每次移位那一行；那一眼和为什么走完 → [(哪一条, 说明)]。"""
    bad = []
    for k, dtype in (("phase", np.int8), ("z0", np.float64), ("known", bool), ("past", bool)):
        bad += [] if same(rec[f"leave_{k}"], np.array(x.extra[k], dtype=dtype)) else [("离开", f"leave_{k} 那一列")]
    old, eye = (lambda R: [{k: v for k, v in r.items() if k not in ("why", "glance")} for r in R]), (lambda R: [(r.get("why", "没有"), r.get("glance", "没有")) for r in R])
    M = rec["meta"]["moves"]
    return bad + [("离开", "每次移位那一行")] * (old(M) != old(x.moves)) + [("那一眼", "看的是哪一步、升了多少、余量、选了什么、为什么走完")] * (eye(M) != eye(x.moves))


def elbow(rec, x):
    """两个数和关节 4 逐位相同，该读得到的都读得到；中间层只在该看的那一步读。"""
    got, ok, reads = rec[ROWS[0]], rec[ROWS[1]], rec[READS]
    want = np.zeros(len(reads), bool)
    if x.eye_sight.need is not None:
        want[[v["glance"]["step"] - 1 for v in x.moves if v["glance"] is not None]] = True
    return [("肘的两个数", "余量")] * (not same(got, x.eye_slack)) + [("肘的两个数", "读得到没有")] * (ok.dtype != bool or not (ok == x.eye_sight.readable).all()) + [("读了几次", "中间层在不该读的步读了，或者该读的没有读")] * (not same(reads > 0, want))


# ---------------- 去掉新加的，才好和旧记录、别的几支比 ----------------
def without(v):
    if isinstance(v, dict):
        return {k: without(y) for k, y in v.items() if k != "glance"}
    return [without(y) for y in v] if isinstance(v, list) else v


def bare(rec):
    """去掉两个数、读了几次、那一眼、为什么走完，和这一支的数 → 和 S 的记录同一个样子。"""
    m = without(rec["meta"])
    m["moves"] = [{k: v for k, v in r.items() if k != "why"} for r in m["moves"]]
    m.pop("look", None)
    return {**{k: v for k, v in rec.items() if k not in (*ROWS, READS)}, "meta": m}


def front(a, b, s, rule, skip=(), before=False):
    """两份 bare 过的比到第 s 步：X[0] 到 X[s]、第 1 到 s 步的每一列，到那时为止报的事、采样。before：第 s 步当步报的事不比（岔开以后才有的）。"""
    p, q = st.cut_at(a, s), st.cut_at(b, s)
    if before:
        for v in (p, q):
            v["meta"]["events"] = [e for e in v["meta"]["events"] if e["step"] < s]
    lack = [k for k in st.MUST if k != "contact_mask" and (k not in p or k not in q)]
    return [(rule, y) for y in ["contact_mask"] * (hs.contacts(a, s) != hs.contacts(b, s)) + lack + st.apart_by(p, q, skip) + [f"meta 的 {k}" for k in p["meta"] if p["meta"][k] != q["meta"][k]]]


def entire(a, b, rule):
    """两份 bare 过的整局比。"""
    p, q, skip = a["meta"], b["meta"], OWN_META | {"away"}
    lack = [k for k in st.MUST if k not in a or k not in b]
    return [(rule, k) for k in lack + sorted(set(a) ^ set(b)) + st.apart_by(a, b)] + [(rule, f"meta 的 {k}") for k in sorted((set(p) | set(q)) - skip) if p.get(k) != q.get(k)]


def fork_at(p, q):
    """两支依次看每一次第一次升够的那一刻：第一次一个走、一个不走，看的是第几步的状态；始终一样 → None。"""
    return next((a["step"] for a, b in zip(p.eye_looks, q.eye_looks) if a["went"] != b["went"]), None)


def ways(R, X):
    """乙一个编号的四支。R、X：{支: bare 过的记录}、{支: Tale}。→ (问题, 核了多少)。"""
    bad, n = [], Counter()
    for w in (LEAVE, EARLY, LOOK):                                  # 现在那支和别的：到第一次该离开的移位开始以前
        d, s, all_ = st.twins(R[NOW], R[w], X[NOW], X[w])
        bad += [(w, r, y) for r, y in d]
        n.update({"几支 开头": 1, "几支 开头 步": s, "没有离开、整局同现在": all_ and w == LOOK})
    for a, b in ((LEAVE, EARLY), (LOOK, LEAVE), (LOOK, EARLY)):
        t = fork_at(X[a], X[b])
        bad += [(a, "选得一样的那一段", y) for _, y in (entire(R[a], R[b], "") if t is None else front(R[a], R[b], t, "", before=True))]
        n.update({"几支 选择": 1, "几支 选择 步": len(R[a]["action_cmd"]) if t is None else t})
    x, once = X[LOOK], sum(v["left"] for v in X[LOOK].moves) <= 1
    n["看一眼 归类"] += 1
    if once:                                                        # 整局等于其中一支，等于哪一支由那一眼定
        g = x.eye_looks[0] if x.eye_looks else None
        who = [w for w in (LEAVE, EARLY) if fork_at(x, X[w]) is None]
        want = [LEAVE, EARLY] if g is None or g["by_s"] else [EARLY] if g["went"] else [LEAVE]
        bad += [(LOOK, "选得一样的那一段", "整局该等于哪一支")] * (who != want)
        n["看一眼 整局同" + ("两支" if len(want) > 1 else {LEAVE: "退开", EARLY: "够 8 就走"}[want[0]])] += 1
    else:
        n["看一眼 离开过两次以上"] += 1
    return bad, n


def should_differ(rec, old, t):
    """第 t + 1 步的命令和旧记录不同 → 不对的。"""
    return [("该动的动在那一眼的下一步", y) for _, y in st.should_differ(rec, old, t)]


def against_old(rec, x, line, old, regions, num):
    """甲的一局和 S 的旧记录比。该怎样，从旧记录自己推：依次看旧记录里每一次第一次升够的那一刻，头一个该走的那一眼就是岔开的地方；一个都没有就整局相同 → (问题, 核了多少, 头一次离开的那一眼怎样)。"""
    was, d = story(old, dict(line, way=NOW if line["way"] == NOW else LEAVE), regions, num)
    if d:
        return [("旧记录配没配对", "推不出来")], {}, None
    mine, w = bare(rec), line["way"]
    y, looks = num.eyes[w], was.eye_looks
    goes = [g["step"] for g in looks if not g["by_s"] and y.at is not None and (y.need is None or y.readable and g["slack"] >= y.need)]
    kind = "没离开" if not any(v["left"] for v in was.moves) else "没升够" if not looks else "走" if goes[:1] == [looks[0]["step"]] else "接着抬"
    if not goes:
        return st.as_old(mine, old), {f"甲 整局 {w}": 1}, kind
    t = goes[0]
    bad = [] if [g["step"] for g in x.eye_looks if g["went"]][:1] == [t] else [("该动的动在那一眼的下一步", "那一眼不在同一步，或者没有走")]
    return bad + front(mine, bare(dict(old, meta=dict(old["meta"], look=None))), t, "和旧记录的前段", before=True) + should_differ(rec, old, t), {f"甲 该动 {w}": 1, "甲 前段 步": t}, kind


# ======================================================================
# 一局一支
# ======================================================================
KEYS = (*st.KEYS, "looks", "after")
KEY_SAY = {**st.KEY_SAY, "looks": "每次那一眼", "after": "早走以后"}


def which(x, v):
    """这次移位是第几次交接（从 0 数）：start_checks 里 step 相同的那一条。"""
    return next(j for j, c in enumerate(x.checks) if c["step"] == v["step"])


def last_step(x, v):
    """这次移位走的最后一步；一步都没走的是开始那一步。"""
    own, old = x.extra["phase"], x.rows["phase"]
    upto = next((w["step"] for w in x.moves if w["step"] > v["step"]), len(own))
    return max((s for s in range(v["step"] + 1, upto + 1) if own[s - 1] or old[s - 1] >= 0), default=v["step"])


def arm(rec, line, x):
    """一局一支的一行：S 那几项，为什么走完照这次的五种另写，再加那一眼、早走以后。"""
    y = st.arm(rec, line, x)
    gone = [v for v in x.moves if v["left"]]
    for r, v in zip(y["leaves"], gone, strict=True):
        r[1] = WHY.get(v["why"])
    y["lost"] = sum(v["why"] == STUCK for v in gone)
    y["looks"] = [[which(x, v), g["step"], g["step"] - v["step"] - v["open"], 1000 * g["rise"], g["slack"], g["ok"], g["go"]] for v in gone for g in [v["glance"]] if g is not None]
    y["after"], old = [], x.rows["phase"]
    for v in gone:
        if v["why"] not in (SPARE, RISEN):
            continue
        t, e = v["glance"]["step"], last_step(x, v)
        z, m = rec["state_eef_pos"][t:e + 1, 2], x.eye_slack[t:e + 1]
        side, flat = m >= 0, [s for s in range(t + 1, e + 1) if old[s - 1] == 1]
        y["after"].append([which(x, v), sum(old[s - 1] == 0 for s in range(t + 1, e + 1)), 1000 * float(z.max() - z[0]), float(m.min()), bool(x.eye_slack[flat[FIFTH - 1]] >= 0) if len(flat) >= FIFTH else None, int((side[:-1] & ~side[1:]).sum()), int((~side[:-1] & side[1:]).sum()), bool(side[-1])])
    return y


row_of = st.row_of


def steps_of(rows):
    """逐局的每一项，另写的脚本要一个一个对上。"""
    return {f"{r['cell']} {w} {r['episode']}": [a[c] for c in KEYS] for r in rows for w, a in r["arms"].items()}


# ======================================================================
# 岔口表：同一刻，接着抬和马上走，两个结局
# ======================================================================
LACK = NEVER_LEFT, TOO_LOW, S_DONE, NO_NEXT = "没有离开过", "没升够 8 厘米", "S 在同一步自己走完", "没有下一步"
NOT_HERE = "不适用"                                                 # 抽屉格没有酒瓶那两项


def bin_of(m):
    return sum(m >= v for v in EDGES)


def outcome(line, rec, x, y, s):
    """一支从 X[s] 开始的那次移位以后怎样。y：arm 的那一行。"""
    v = next(v for v in x.moves if v["step"] == s)
    j = which(x, v)
    c, i = x.checks[j], rec["meta"]["state_objects"].index(BOTTLE)
    far = c.get("dist_after")
    why = None if far is not None else "没退开，交还" if v["why"] == STUCK else "步数到顶，移位还在半路" if x.finish == "max_total_steps" else "收尾的时候移位还在半路"
    here = line["cell"] in (*st.TOPS, "rack_1")
    return {"文件": line["path"], "移位结束": last_step(x, v), "为什么走完": WHY.get(v["why"]), "离起始区域": far, "没有的原因": why, "回来": bool(c["repositioned"] and far is not None and far < st.BACK_BY), "酒瓶在": y["held"][0] if here else NOT_HERE,
            "歪": float(wt.lean(rec["state_obj_quat"][0, i], rec["state_obj_quat"][-1:, i])[0]) if here else NOT_HERE, "整串": y["true"], "碰倒": y["bump"], "步数": y["steps"], "收尾": y["finish"], "以后又离开": sum(w["left"] and w["step"] > s for w in x.moves)}


def fork(lines_, R, X, A, regions):
    """只收第一次离开。lines_、R、X、A：{支: 清单里那一项、记录、Tale、arm 的行}，用退开、够 8 就走两支。→ (一行, None)，或者 (None, 没收的原因)。"""
    p, q = X[LEAVE], X[EARLY]
    v = next((v for v in p.moves if v["left"]), None)
    if v is None:
        return None, NEVER_LEFT
    g = next((g for g in p.eye_looks if g["start"] == v["step"]), None)
    if g is None:
        return None, TOO_LOW
    if g["by_s"]:
        return None, S_DONE
    s, t, line, j = v["step"], g["step"], lines_[LEAVE], which(p, v)
    if min(len(R[w]["action_cmd"]) for w in (LEAVE, EARLY)) <= t:
        return None, NO_NEXT
    if fork_at(p, q) != t:
        raise ValueError("两支不是在这一眼岔开的")
    text = p.checks[j]["instruction"]
    return {"格": line["cell"], "场景": line["scene"], "起点": line["episode"] % ad.STARTS, "编号": line["episode"], "种子": line["seed"], "第几次交接": j + 1, "指令": text, "目标位置": [float(a) for a in regions[text]["pos_mean"]], "s": s, "t": t, "升": g["rise"], "余量": g["slack"], "档": BINS[bin_of(g["slack"])],
            **{who: outcome(lines_[w], R[w], X[w], A[w], s) for who, w in (("接着抬", LEAVE), ("马上走", EARLY))}}, None


def split(F, cells):
    """照余量分档：每档几个岔口，手、整串、酒瓶各四种结局几个。"""
    out = {}
    for c, who in [(c, (c,)) for c in cells] + [("柜顶 4 格", st.TOPS)]:
        out[c] = {}
        for b in BINS:
            g = [f for f in F if f["格"] in who and f["档"] == b]
            y = {"岔口": len(g)}
            for name, k in (("手", "回来"), ("整串", "整串"), ("酒瓶", "酒瓶在")):
                v = [(f["马上走"][k], f["接着抬"][k]) for f in g if f["马上走"][k] != NOT_HERE]
                y[name] = {"两支都": sum(a and b_ for a, b_ in v), "都没": sum(not a and not b_ for a, b_ in v), "只有马上走": sum(a and not b_ for a, b_ in v), "只有接着抬": sum(b_ and not a for a, b_ in v)} if c != "drawer_8" or k != "酒瓶在" else None
            out[c][b] = y
    return out


# ======================================================================
# 判据、提议
# ======================================================================
TOPS, OTHERS, ALL = st.TOPS, st.OTHERS, st.ALL
FIVE = ("一", "二", "三", "四", "五")
TESTS = {**{i: (*st.TESTS[i], LOOK, NOW) for i in FIVE}, "六": ("back", TOPS, LOOK, EARLY), "七": ("back", TOPS, LOOK, LEAVE)}      # 数哪一项，哪几格，谁减谁
TOLD = {**st.TOLD, "六": "看肘有没有用：手回得来", "七": "比原样的 S 强不强：手回得来"}
PAIRS = {"一": 800, "二": 800, "三": 800, "四": 400, "五": 1200, "六": 800, "七": 800}
COUNTED = st.COUNTED
SIDES = ((LOOK, NOW), (EARLY, NOW), (LEAVE, NOW), (LOOK, EARLY), (LOOK, LEAVE), (EARLY, LEAVE))      # 两两六对，都只描述


def picks():
    return np.random.default_rng(SEED_DRAW).integers(0, ad.STARTS, (DRAWS, len(st.SCENES), ad.STARTS))


def passes(c, i):
    """正好碰线算没过。"""
    end, most = LINE[i]
    return bool(c[end] < most if end == "hi" else c[end] > most)


def tests(rows, pick):
    """→ (看一眼的七条, 过没过, 够 8 就走对现在的五条, 过没过)。"""
    C = {i: st.contrast(rows, cells, pick, key, a, b) for i, (key, cells, a, b) in TESTS.items()}
    E = {i: st.contrast(rows, TESTS[i][1], pick, TESTS[i][0], EARLY, NOW) for i in FIVE}
    return C, {i: passes(C[i], i) for i in C}, E, {i: passes(E[i], i) for i in E}


def grouped(rows, pick):
    """第六、第七条换一种算法：第六条只在“不够”那一组里算 退开 − 够 8 就走，第七条只在“够”那一组里算 够 8 就走 − 退开，别的填零。→ {条: {diff, lo, hi, 逐对和直接减的不同几个}}"""
    out = {}
    for i, enough, a, b in (("六", False, LEAVE, EARLY), ("七", True, EARLY, LEAVE)):
        cells, off = [], 0
        for c in TOPS:
            g = []
            for r in rows:
                if r["cell"] != c:
                    continue
                A, look = r["arms"], r["arms"][LOOK]["looks"]
                d = int(A[a]["back"]) - int(A[b]["back"]) if look and look[0][6] == enough else 0
                off += d != int(A[LOOK]["back"]) - int(A[TESTS[i][3]]["back"])
                g.append((r["start"], d))
            cells.append((next(r["scene"] for r in rows if r["cell"] == c), g))
        out[i] = {**st.spread(cells, pick), "不同": off}
    return out


def propose(five, sixth, other, halt, halt_other):
    """five：看一眼的前五条全过没有；sixth：第六条；other：够 8 就走的五条全过没有；halt、halt_other：看一眼、够 8 就走碰没碰停点。→ (提议哪一支或 None, 为什么)。只给建议，什么都不打开。"""
    if not five:
        return None, "看一眼的前五条没有全过：都不提议"
    pick, why = (LOOK, "看一眼五条全过，第六条也过") if sixth else (EARLY, "看一眼五条全过，第六条没过；够 8 就走的五条也全过，更简单") if other else (LOOK, "看一眼五条全过，第六条没过；够 8 就走的五条没有全过")
    return (None, f"{why}；可是{WAY[pick]}碰了停点：先不提议，也不换另一支") if (halt if pick == LOOK else halt_other) else (pick, why)


# ======================================================================
# 只描述的
# ======================================================================
mid = st.mid


def describe(rows):
    """{格: {支: {…}}}。交接从 1 数：第 1 次是第一句到第二句。"""
    out = {}
    for c in ALL:
        mine, D = [r for r in rows if r["cell"] == c], {}
        for w in ARMS:
            A = [r["arms"][w] for r in mine]
            short, col = [a for a in A if not a["whole"]], lambda k, A=A: [v for a in A for v in a[k]]
            y = {"n": len(A), **{KEY_SAY[k]: sum(a[k] for a in A) for k in (*COUNTED, "tipped", "stand", "home", "whole", "lost")}, "步数": mid([a["steps"] for a in A]), "提前结束": mid([a["steps"] for a in short]), "怎么结束": dict(sorted(Counter(a["finish"] for a in A).items()))}
            for i in range(len(A[0]["done"])):
                y[f"第 {i + 1} 句"] = {"报完成": sum(a["done"][i] for a in A), "末帧成立": sum(a["held"][i] for a in A)}
            for j in range(len(A[0]["done"]) - 1):
                H, L, G, B = ([v for v in col(k) if v[0] == j] for k in ("hands", "leaves", "looks", "after"))
                z = {"报完成": len(H), "在区外": sum(h[1] for h in H), "离开": sum(h[2] for h in H), "交还": sum(h[3] for h in H), "报完成那一步手碰着上层抽屉": sum(h[4] for h in H), "以后新碰 次": sum(h[5] for h in H), "以后新碰 局": sum(h[5] > 0 for h in H)}
                z |= {f"走完：{k}": sum(v[1] == k for v in L) for k in WHY.values()} | {"走到一半": sum(v[1] is None for v in L), "松手 局": sum(v[2] > 0 for v in L), "松手 步": mid([v[2] for v in L if v[2]]), "往上 步": mid([v[3] for v in L if v[3]])}
                for name, g in (("", [v for v in L if v[1] != WHY[STUCK]]), ("没退开的 ", [v for v in L if v[1] == WHY[STUCK]])):
                    z |= {f"{name}{k}": mid([v[i] for v in g]) for i, k in ((4, "升"), (5, "最远偏"), (6, "净移"), (7, "关节 4 离开前"), (8, "关节 4 离开后"))}
                for k, part in enumerate(st.PARTS):
                    g = [p[1][k] for p in col("parts") if p[0] == j and p[1][k]]
                    z[part] = {"局": len(g), "步": mid([v[0] for v in g]), "碰酒瓶 步": sum(v[1] for v in g), "碰酒瓶 局": sum(v[1] > 0 for v in g), "歪": mid([v[2] for v in g]), "挪": mid([v[3] for v in g])}
                z["那一眼"] = {"局": len(G), "往上第几步": mid([v[2] for v in G]), "升": mid([v[3] for v in G]), "余量": mid([v[4] for v in G]), "读不到": sum(v[5] is False for v in G), "选了走": sum(v[6] for v in G)}
                free = [v for v in B if not v[1]]
                z["早走以后"] = {"局": len(B), "要先抬 局": len(B) - len(free), "又往上": mid([v[2] for v in free]), "余量最小": mid([v[3] for v in B]), "第 5 步在里侧": sum(v[4] is True for v in B), "第 5 步在外侧": sum(v[4] is False for v in B), "不满 5 步": sum(v[4] is None for v in B), "里到外 局": sum(v[5] > 0 for v in B), "外到里 局": sum(v[6] > 0 for v in B), "末了在里侧": sum(v[7] for v in B)}
                y[f"第 {j + 1} 次交接"] = z
            waits, shelf = [a["wait"] for a in A if a["wait"]], [a["drawer"] for a in A if a["drawer"]]
            if waits:
                y["等着的 80 步"] = {"局": len(waits), "报完成那一步手碰着上层抽屉": sum(v[0] for v in waits), "新碰 次": sum(v[1] for v in waits), "碰酒瓶 步": sum(v[2] for v in waits), "碰酒瓶 局": sum(v[2] > 0 for v in waits), "歪": mid([v[3] for v in waits]), "挪": mid([v[4] for v in waits])}
            if shelf:
                y["上层抽屉"] = {"局": len(shelf), "报完成时拉开": mid([v[0] for v in shelf]), "末帧拉开": mid([v[1] for v in shelf]), "又不算开着了": sum(v[2] for v in shelf)}
            D[w] = y
        D["多花几步"] = {w: mid([r["arms"][w]["steps"] - r["arms"][NOW]["steps"] for r in mine if r["arms"][w]["whole"] and r["arms"][NOW]["whole"]]) for w in (LEAVE, EARLY, LOOK)}
        out[c] = D
    return out


def report(rows, F, lack):
    """F：岔口表。lack：{格: {没收的原因: 几局}}。"""
    pick = picks()
    C, ok, E, ok_e = tests(rows, pick)
    each = {f"{a} − {b}": {KEY_SAY[k]: st.contrast(rows, ALL, pick, k, a, b)["each"] for k in COUNTED} for a, b in SIDES}
    halt = {w: sorted(c for c in ALL if each[f"{w} − {NOW}"][KEY_SAY["true"]][c]["diff"] <= STOP_LINE) for w in (LOOK, EARLY)}
    pick_, why = propose(all(ok[i] for i in FIVE), ok["六"], all(ok_e.values()), bool(halt[LOOK]), bool(halt[EARLY]))
    return {"tests": C, "ok": ok, "early": E, "early_ok": ok_e, "grouped": grouped(rows, pick), "halt": halt, "propose": {"哪一支": pick_, "为什么": why}, "each": each, "cells": describe(rows), "bins": split(F, ALL), "forks": {c: {"收了": sum(f["格"] == c for f in F), **{k: lack[c].get(k, 0) for k in LACK}} for c in ALL}}


# ======================================================================
# 预测、怎么读
# ======================================================================
BETS = {"Claude": {"一": (True, 38, 55), "二": (True, 30, 43), "三": (True, 20, 34), "四": (True, 0, 8), "五": (True, -12, -5), "六": (True, 20, 34), "七": (True, 22, 36), "八": (None, -8, 10)},
        "Astra": {"一": (True, 31, 46), "二": (True, 30, 43), "三": (True, 13, 25), "四": (True, -1, 8), "五": (True, -9, -3), "六": (True, 15, 30), "七": (True, 15, 28), "八": (None, -13, 5)}}      # (过不过, 差从几到几)；八：够 8 就走 − 现在，手回得来，柜顶 4 格


def predictions(R):
    """→ [(谁, 第几条, 怎么说的, 实际, 对不对)]。按点估计判，“之间”含两端。"""
    out = []
    for who, bets in BETS.items():
        for n, (i, (want, a, b)) in enumerate(bets.items(), 1):
            diff = R["early"]["三"]["diff"] if want is None else R["tests"][i]["diff"]
            say = f"够 8 就走 − 现在，手回得来，柜顶 4 格：差在 {a:+g}～{b:+g}" if want is None else f"第{i}条{'过' if want else '没过'}，差在 {a:+g}～{b:+g}"
            got = f"{float(diff):+.2f}" if want is None else f"{'过' if R['ok'][i] else '没过'}，{float(diff):+.2f}"
            out.append((who, n, say, got, bool((want is None or R["ok"][i] == want) and a <= diff <= b)))
    return out


def reading(R):
    """照设计第 8 节怎么读 → [[看到什么, 怎么读]]。"""
    ok, out, p = R["ok"], [], R["propose"]["哪一支"]
    five = all(ok[i] for i in FIVE)
    if five and ok["六"]:
        out.append(["看一眼五条都过，第六条过", "在这几串里，看一眼比现在好，手回得来的也比一律早走多 5 个点以上。" + ("提议给新入口打开“看一眼”，协议多两个数，由 Jingqi 定。" if p else "") + ("第七条也过：一律早走、一律接着抬都不如它" if ok["七"] else "第七条没过，不能说一律接着抬不如它")])
    if five and not ok["六"]:
        out.append(["看一眼五条都过，第六条没过", "没证实看肘比一律早走多救回 5 个点以上。" + {EARLY: "够 8 就走的五条也都过：提议它，因为更简单，不说两支一样好", LOOK: "够 8 就走的五条没有都过：提议看一眼，写明第六条没过", None: ""}[p]])
    if not ok["三"]:
        out.append(["第三条没过", "手回得来的，没证实多了 10 个点以上，不提议。不调线、不调高度、不加步数；照余量分档那张表写清楚，回头谈换个走法，或者让它学"])
    if ok["三"] and not (ok["一"] and ok["二"]):
        out.append(["第一、二条有没过的，第三条过", "手回得来的，证实多了 10 个点以上；没过的那条没证实。看松手、往上、横着走三段，只描述，不定因"])
    if not ok["四"]:
        out.append(["第四条没过", "没证明不弄坏别的，不打开"])
    if not ok["五"]:
        out.append(["第五条没过", "没证明不多碰倒，不打开"])
    if not ok["七"]:
        out.append(["第七条没过", "没证实看一眼比一律接着抬多救回 5 个点以上；不影响提议"])
    if five and p is None:
        out.append(["要提议的那支碰了停点", f"不提议，也不换另一支，先查那一格：{R['propose']['为什么']}"])
    return out


def numbers(R):
    """报表里的数，摊平成 {名字: 数}：另写的脚本从原始记录重算，要全都对得上。"""
    out = {}

    def put(head, v):
        for k, x in v.items():
            put(f"{head} {k}", x) if isinstance(x, dict) else out.__setitem__(f"{head} {k}", x)
    put("T", {k: v for k, v in R.items() if k != "propose"})
    return wt.tame(out | {"T 提议": R["propose"]["哪一支"], **{f"预测 {w} {n}": right for w, n, *_, right in predictions(R)}})


# ======================================================================
# 报表
# ======================================================================
NAME = st.NAME
WAY = {NOW: "现在", LEAVE: "退开", EARLY: "够 8 就走", LOOK: "看一眼"}
pc, span = st.pc, st.span


def verdict(c, i, a, b, ok):
    end, most = LINE[i]
    return [f"{i}、{TOLD[i]}", f"{WAY[a]} − {WAY[b]}", f"{len(c['each'])} 格 {c['n']:,} 对", f"{c['a']:,} / {c['b']:,}", pc(c["diff"], "+.2f"), f"{pc(c['lo'], '+.2f')}～{pc(c['hi'], '+.2f')}", f"{'下' if end == 'lo' else '上'}界 {'>' if end == 'lo' else '<'} {most:+d}", "**过**" if ok else "**没过**"]


def lines(R):
    out, D = [], R["cells"]
    add = lambda *v: out.extend([*v, ""])
    arms = [(c, w) for c in ALL for w in ARMS]
    who = lambda c, w: [NAME[c], WAY[w]]
    head = ["", "谁减谁", "几格几对", "前 / 后", "差", "95% 区间", "线", "过没过"]
    add("## 看一眼的七条", "百分点，格与格等权；95% 区间按 50 个起点整簇重抽一万次，逐条的，没有合起来校正。碰线算没过。", "", *hs.table(head, [verdict(R["tests"][i], i, TESTS[i][2], TESTS[i][3], R["ok"][i]) for i in TESTS]))
    add("## 够 8 就走，对现在的同样五条", *hs.table(head, [verdict(R["early"][i], i, EARLY, NOW, R["early_ok"][i]) for i in FIVE]))
    halt = lambda w: "、".join(NAME[c] for c in R["halt"][w]) or "没有碰到"
    add("## 提议哪一支（照设计第 5 节写死的次序，只是建议，开不开由 Jingqi 定）", f"**{WAY.get(R['propose']['哪一支'], '都不提议')}**：{R['propose']['为什么']}。", f"工程停点（哪一格的整串真的成，比现在低 8 个百分点或者更多）：看一眼 {halt(LOOK)}；够 8 就走 {halt(EARLY)}。")
    add("第六、第七条换一种算法（第六条只算“不够”的那组，第七条只算“够”的那组，别的填零）：", "", *hs.table(["", "差", "95% 区间", "逐对和直接减的不同"], [[i, pc(v["diff"], "+.2f"), f"{pc(v['lo'], '+.2f')}～{pc(v['hi'], '+.2f')}", v["不同"]] for i, v in R["grouped"].items()]))
    add("## 做成：每一格、每一支", "整串真的成 = 每一句都报完成，而且末帧每一句的谓词都还成立。后两列各看一半。")
    add(*hs.table(["格", "支", "整串真的成", "每句报完成", "末帧都成立", "第一句留得住", "手回得来", "留住、也回来的", "后一句本来就在区里"], [[*who(c, w), *(f"{v[KEY_SAY[k]]}/{v['n']}" for k in ("true", "won", "last", "kept", "back", "both")), v[KEY_SAY["home"]]] for c, w in arms for v in [D[c][w]]]))
    add("## 照那一刻的余量分档", "用岔口表的行：同一局，第一次离开、第一次升够 8 厘米的那一刻，马上走（够 8 就走那支）和接着抬（退开那支）各怎样。手回没回来看这一次交接。这张表不拿来改线。")
    for name, k in (("手回来", "手"), ("整串真的成", "整串"), ("酒瓶还在该在的地方", "酒瓶")):
        add(f"### {name}", *hs.table(["格", "余量（弧度）", "几个岔口", "两支都", "都没", "只有马上走", "只有接着抬"], [[NAME.get(c, c), b, v["岔口"], *v[k].values()] for c, B in R["bins"].items() for b, v in B.items() if v["岔口"] and v[k]]))
    add("## 岔口表收了几行", "整张表在 `forks.json`，这次只存，不训练，不写哪种选择更好。每格收的加没收的正好是这一格的局数。", "", *hs.table(["格", "收了", *LACK], [[NAME[c], *v.values()] for c, v in R["forks"].items()]))
    for s, V in R["each"].items():
        a, b = s.split(" − ")
        add(f"## {WAY[a]} − {WAY[b]}：每一格，只描述", "丢 = 后面那支成、前面那支没成；救 = 反过来。McNemar 精确检验、按起点整簇翻符号都没有校正。" if (a, b) == SIDES[0] else "")
        add(*hs.table(["看哪一项", "格", "前", "后", "差", "95% 区间", "丢", "救", "McNemar", "翻符号"], [[k, NAME[c], v["a"], v["b"], pc(v["diff"]), f"{pc(v['lo'])}～{pc(v['hi'])}", v["lost"], v["won"], pc(v["p"], ".4f"), pc(v["flip"], ".4f")] for k, U in V.items() for c, v in U.items()]))
    add("## 各句做成多少", *hs.table(["格", "支", "每一句：报完成，末帧还成立"], [[*who(c, w), "；".join(f"{k}：{x['报完成']}，{x['末帧成立']}" for k, x in D[c][w].items() if re.fullmatch(r"第 \d+ 句", k))] for c, w in arms]))
    add("## 几步，提前结束的", *hs.table(["格", "支", "步数，中位（最小～最大）", "走完剧本", "提前结束", "在第几步", "怎么结束的"], [[*who(c, w), span(v["步数"]), v[KEY_SAY["whole"]], v["提前结束"]["n"], span(v["提前结束"]), "；".join(f"{k} {n}" for k, n in v["怎么结束"].items())] for c, w in arms for v in [D[c][w]]]))
    add(*hs.table(["格", "支", "和现在都走完的几对", "多花几步，中位（最小～最大）"], [[NAME[c], WAY[w], v["n"], span(v, "+.1f")] for c in ALL for w, v in D[c]["多花几步"].items()]))
    add("## 碰倒别的，酒瓶还站不站着", *hs.table(["格", "支", "碰倒 末帧", "碰倒 途中", "末帧酒瓶还站着（歪不到 30 度）"], [[*who(c, w), v[KEY_SAY["bump"]], v[KEY_SAY["tipped"]], v[KEY_SAY["stand"]]] for c, w in arms for v in [D[c][w]]]))
    hand = [(c, w, j, v) for c, w in arms for j, v in D[c][w].items() if j.endswith("次交接")]
    add("## 每次交接：离开", "松手、往上几步，升、偏、移是毫米，关节 4 是弧度；都是中位（最小～最大）。没退开的单独列在后面那张表。")
    add(*hs.table(["格", "支", "哪次", "报完成", "在区外", "离开", "交还", *WHY.values(), "走到一半", "松手几局", "往上几步", "升", "最远偏", "净移", "关节 4 离开前", "关节 4 离开后"], [[*who(c, w), j, v["报完成"], v["在区外"], v["离开"], v["交还"], *(v[f"走完：{k}"] for k in WHY.values()), v["走到一半"], v["松手 局"], span(v["往上 步"]), span(v["升"]), span(v["最远偏"]), span(v["净移"]), span(v["关节 4 离开前"], ".3f"), span(v["关节 4 离开后"], ".3f")] for c, w, j, v in hand if w != NOW]))
    lost = [(c, w, j, v) for c, w, j, v in hand if v[f"走完：{WHY[STUCK]}"]]
    add(*(["没退开的：", "", *hs.table(["格", "支", "哪次", "几局", "升", "最远偏", "净移", "关节 4 离开前", "交还那一步"], [[*who(c, w), j, v[f"走完：{WHY[STUCK]}"], *(span(v[f"没退开的 {k}"], f) for k, f in (("升", ".1f"), ("最远偏", ".1f"), ("净移", ".1f"), ("关节 4 离开前", ".3f"), ("关节 4 离开后", ".3f")))] for c, w, j, v in lost])] if lost else ["没有一局没退开。"]))
    add("## 那一眼", "升是毫米，余量是弧度。够 8 就走那支不看余量，空着。", "", *hs.table(["格", "支", "哪次", "看了几局", "往上第几步", "升", "余量", "读不到", "选了走"], [[*who(c, w), j, g["局"], span(g["往上第几步"]), span(g["升"]), span(g["余量"], ".3f"), g["读不到"], g["选了走"]] for c, w, j, v in hand if w in (EARLY, LOOK) for g in [v["那一眼"]]]))
    add("## 早走以后", "从那一眼看的状态数到这次移位结束。又往上多少毫米，只算不用先抬的；余量是弧度，不小于 0 算里侧。", "", *hs.table(["格", "支", "哪次", "早走几局", "要先抬的", "又往上", "余量最小到", "横着走第 5 步：里侧 / 外侧 / 不满 5 步", "里到外", "外到里", "末了在里侧"], [[*who(c, w), j, g["局"], g["要先抬 局"], span(g["又往上"]), span(g["余量最小"], ".3f"), f"{g['第 5 步在里侧']} / {g['第 5 步在外侧']} / {g['不满 5 步']}", g["里到外 局"], g["外到里 局"], g["末了在里侧"]] for c, w, j, v in hand if w in (EARLY, LOOK) for g in [v["早走以后"]]]))
    add("## 松手、往上、横着走：手碰酒瓶几步，酒瓶歪几度、挪几毫米", "都是这一段末和这一段开头比。几支同样的头几步在做不同的事，不直接比。老抬升是老四段自己的那一段。")
    add(*hs.table(["格", "支", "哪次", "哪段", "几局", "几步", "碰着酒瓶 局/步", "歪", "挪"], [[*who(c, w), j, k, x["局"], span(x["步"]), f"{x['碰酒瓶 局']}/{x['碰酒瓶 步']}", span(x["歪"]), span(x["挪"])] for c, w, j, v in hand for k in st.PARTS for x in [v[k]] if x["局"]]))
    add("## 手碰上层抽屉", "从报完成那一步数到后一句的移位走完，或者交还；后一句不移位的只看报完成那一步。只说碰着上层抽屉，不说碰着哪一块。")
    add(*hs.table(["格", "支", "哪次", "报完成", "那一步碰着", "以后新碰 局/次"], [[*who(c, w), j, v["报完成"], v["报完成那一步手碰着上层抽屉"], f"{v['以后新碰 局']}/{v['以后新碰 次']}"] for c, w, j, v in hand]))
    add("抽屉·碗·开炉，上层抽屉：", "", *hs.table(["支", "几局", "报完成时拉开，毫米", "末帧拉开", "报完成时开着、末帧不算开着了"], [[WAY[w], v["局"], span(v["报完成时拉开"]), span(v["末帧拉开"]), v["又不算开着了"]] for w in ARMS for v in [D["drawer_8"][w].get("上层抽屉")] if v]))
    add("瓶·等·碗炉，等着的 80 步：", "", *hs.table(["支", "几局", "报完成那一步碰着上层抽屉", "新碰", "碰着酒瓶 局/步", "酒瓶歪", "酒瓶挪"], [[WAY[w], v["局"], v["报完成那一步手碰着上层抽屉"], v["新碰 次"], f"{v['碰酒瓶 局']}/{v['碰酒瓶 步']}", span(v["歪"]), span(v["挪"])] for w in ARMS for v in [D["pause_1"][w].get("等着的 80 步")] if v]))
    add("## 预测", "按点估计判，“之间”含两端，连着写的都对才算。", "", *hs.table(["谁", "第几条", "怎么猜的", "实际", "对不对"], [[w, n, say_, got, "对" if right else "不对"] for w, n, say_, got, right in predictions(R)]))
    add("## 照第 8 节怎么读", *hs.table(["看到什么", "怎么读，下一步"], reading(R)))
    return out


assert len(list(combinations(ARMS, 2))) == len(SIDES)               # 两两都列了


if __name__ == "__main__":
    from cerebel.evaluation import elbow_synth
    elbow_synth.main()
