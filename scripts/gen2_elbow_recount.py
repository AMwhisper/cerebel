"""看一眼肘（T）：另写的一份重算，和 evaluation/elbow_stats.py 分开写，不导入 cerebel，转动自己写，只用 numpy 和标准库。

    python scripts/gen2_elbow_recount.py runs/gen2_elbow --regions data/cerebel/start_regions.json
从乙的逐步记录重新数每一局的每一项、岔口表的每一行，再算报表里的每一个数；不是策略发的命令也照公式另算，只查差多少。
看的是哪几列：状态（肘的余量只从 flat 里的关节 4 算）、谓词、谁发的、第几句（stage）、碰着什么。记下来的两个数、阶段、每次移位那一行、那一眼、中间层报的事，一概不用。
什么时候开始移位、松手几步、往上几步、哪一步第一次升够 8 厘米、该不该走、老四段走到哪一段，都从状态自己推。结果印成一行 JSON：{"数", "支", "岔口", "命令差"}。
"""
import argparse
import json
import math
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import numpy as np

BOWL, CHEESE, BOTTLE, PLATE = ORDER = ("akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1")
UPTOP, STOVE, DISH, FIRE, PULL, INTO, RACK = "把酒瓶放到柜顶", "放到炉子", "放到盘子", "打开炉子", "打开上层抽屉", "把碗放进上层抽屉", "把酒瓶放到酒架"
WORDS = {                                                           # 短句: (整句, 谓词在哪一列的第几个)
    STOVE: ("put the bowl on the stove", "follow_pred", 0), UPTOP: ("put the wine bottle on top of the cabinet", "follow_pred", 1), DISH: ("put the bowl on the plate", "follow_pred", 4), FIRE: ("turn on the stove", "follow_pred", 5),
    PULL: ("open the top drawer of the cabinet", "leave_pred", 0), INTO: ("put the bowl in the top drawer of the cabinet", "leave_pred", 1), RACK: ("put the wine bottle on the rack", "leave_pred", 2)}
CELL = {                                                            # 格: (场景, 依次说的话, 碰倒不看的, 报做完以后等几步)
    "top_1": (1, (UPTOP, STOVE), {BOTTLE, BOWL}, 0), "top_9": (9, (UPTOP, DISH), {BOTTLE, BOWL, PLATE}, 0), "top_8": (8, (UPTOP, FIRE), {BOTTLE}, 0), "pause_1": (2, (UPTOP, STOVE), {BOTTLE, BOWL}, 80),
    "drawer_8": (3, (PULL, INTO, FIRE), {BOWL}, 0), "rack_1": (10, (RACK, STOVE), {BOTTLE, BOWL}, 0)}
SCENES, ARMS = (1, 2, 3, 8, 9, 10), ("now", "leave", "early", "look")
UP, NEAR, ENOUGH, WIDE, LET, LONG = 0.10, 0.005, 0.05, 0.07, 15, 30      # 往上：升多少、差多少算到、至少升多少、开口、松手几步、最多几步
AT, NEED, FAR = 0.080, 0.1, -0.467                                  # 第一次升到多少时看；余量够不够的线；余量 = FAR − 关节 4
TAIL, CAP, TEN = 20, 980, 10
ENDS = ("看了够", "够 8 就走", "差 5 毫米以内", "满 30 步", "没退开")
LEGS = ("松手", "往上", "老抬升", "横着走")
SEED = 400_000


# ======================================================================
# 转动，xyzw
# ======================================================================
def times(a, b):
    (x, y, z, w), (p, q, r, s) = a, b
    return np.array([w * p + x * s + y * r - z * q, w * q - x * r + y * s + z * p, w * r + x * q - y * p + z * s, w * s - x * p - y * q - z * r])


unit = lambda q: np.asarray(q, float) / np.linalg.norm(q)
back = lambda q: unit(q) * [-1, -1, -1, 1]


def turn(q0, q):
    """从 q 到 q0 的转动向量（世界系）。"""
    d = times(unit(q0), back(q))
    d = d if d[3] >= 0 else -d
    n = float(np.linalg.norm(d[:3]))
    return d[:3] * (2 * math.atan2(n, d[3]) / n if n > 1e-12 else 2.0)


def spun(q, v):
    return times(times(unit(q), np.r_[v, 0.0]), back(q))[:3]


def pull(p0, q0, g, p, q):
    cap = lambda v, m: v if np.linalg.norm(v) <= m else v * m / np.linalg.norm(v)
    return np.r_[cap(np.asarray(p0) - p, 0.05) / 0.05, cap(turn(q0, q), 0.5) / 0.5, g]


def lean(q0, Q):
    """开局时朝上的那条轴，每一帧歪了几度。"""
    up = lambda q: np.stack([2 * (q[..., 0] * q[..., 2] - q[..., 1] * q[..., 3]), 2 * (q[..., 1] * q[..., 2] + q[..., 0] * q[..., 3]), 1 - 2 * (q[..., 0] ** 2 + q[..., 1] ** 2)], -1)
    return np.degrees(np.arccos(np.clip(up(Q) @ up(q0), -1, 1)))


# ======================================================================
# 一局
# ======================================================================
class Run:
    """d：一份记录的各列。"""

    def __init__(self, d, cell, way, regions):
        self.d, self.cell, self.way, self.regions = d, cell, way, regions
        self.scene, self.say, self.free, self.wait = CELL[cell]
        self.P, self.Q, self.O, self.OQ = d["state_eef_pos"], d["state_eef_quat"], d["state_obj_pos"], d["state_obj_quat"]
        g = d["state_gripper_qpos"]
        self.wide, self.cmd, self.who, self.stage, self.slack = g[:, 0] - g[:, 1], d["action_cmd"], d["follow_who"].astype(int), d["stage"].astype(int), FAR - d["flat"][:, 4]
        self.T = len(self.cmd)
        self.done = [self.finished(n) for n in range(len(self.say))]
        self.trips = [self.trip(n) for n in range(1, len(self.say))]

    def true(self, word):
        _, k, i = WORDS[word]
        return self.d[k][:, i]

    def finished(self, n):
        """第 n 句：策略发的步里，谓词连着成立 10 步，第几步。"""
        run, was = 0, None
        for s in (np.flatnonzero((self.who == 0) & (self.stage == n)) + 1).tolist():
            run = (run + 1 if was in (None, s - 1) else 1) if self.true(self.say[n])[s - 1] else 0
            was = s
            if run == TEN:
                return s
        return None

    # ---------------- 一次交接 ----------------
    def looked(self, s):
        """第一次升够，看的是 X[s] → 这一支选不选走；不看的那支是 None。"""
        if self.way == "leave":
            return None
        return True if self.way == "early" else bool(np.isfinite(self.slack[s]) and self.slack[s] >= NEED)

    def climb(self, x, b, p):
        """从第 b + 1 步起往上，起头的高是 p[2]。→ 走到第几步；x 里写上升了多少、那一眼、为什么走完（记录先完了的是 None）。"""
        s = b
        while s < self.T:
            s += 1
            x["go"].append((np.r_[p[:2], p[2] + UP], self.Q[x["start"]]))
            rise = float(self.P[s][2] - p[2])
            own = "差 5 毫米以内" if rise >= UP - NEAR else "满 30 步" if s - b == LONG else None      # 本来就在这一步走完
            if x["eye"] is None and rise >= AT:
                go = self.looked(s)
                x["eye"] = {"step": s, "nth": s - b, "rise": rise, "slack": float(self.slack[s]), "go": go, "own": own is not None}
                if go and own is None:
                    own = "看了够" if self.way == "look" else "够 8 就走"
            if own:
                x["rise"], x["why"] = rise, "没退开" if rise < ENOUGH else own
                break
        x["legs"]["往上"] = (b + 1, s)
        return s

    def trip(self, n):
        """说第 n 句那一刻起的移位 → None = 没说到；不然 {start 从第几行起, out 在不在区外, 各段是第几步到第几步, …}。每一步该去哪也记着。"""
        d = self.done[n - 1]
        if d is None or d + self.wait > self.T:
            return None
        a, r = d + self.wait, self.regions[WORDS[self.say[n]][0]]
        t = np.array(r["pos_mean"], float)
        x = {"n": n, "start": a, "out": bool(np.linalg.norm(self.P[a] - t) > max(3.0 * r["rms_radius"], 0.03)), "left": False, "legs": {}, "go": [], "rise": None, "why": None, "eye": None, "end": a, "arrived": False, "dist": None}
        if not x["out"]:
            return x
        s, p, q = a, self.P[a].copy(), self.Q[a]
        if self.way != "now" and p[2] + UP > t[2]:
            x["left"] = True
            if self.wide[a] < WIDE:                                 # 松手
                k = min(LET, self.T - s)
                x["legs"]["松手"], x["go"], s = (s + 1, s + k), [(p, q)] * k, s + k
                if k < LET:
                    return x | {"end": s}
            s = self.climb(x, s, p)
            if x["why"] in (None, "没退开"):
                return x | {"end": s}
        # 老四段，从此刻的位姿起
        p, q, top = self.P[s].copy(), self.Q[s], max(self.P[s][2], t[2])
        goals = [("老抬升", np.r_[p[:2], top], q), ("横着走", np.r_[t[:2], top], q), ("下降", t, q), ("转手", t, r["quat_mean_xyzw"])]
        for k, (name, g, gq) in enumerate(goals):
            def near(i, k=k, g=g, gq=gq):
                if k == 3:
                    return np.linalg.norm(turn(gq, self.Q[i])) < math.radians(2.0)
                return np.linalg.norm(self.P[i][:2] - g[:2]) < 0.005 if k == 1 else abs(self.P[i][2] - g[2]) < 0.005
            b = s
            while not near(s) and s - b < 60:
                if s == self.T:
                    if s > b:
                        x["legs"][name] = (b + 1, s)
                    return x | {"end": s}
                s += 1
                x["go"].append((g, gq))
            if s > b:
                x["legs"][name] = (b + 1, s)
        return x | {"end": s, "arrived": s > a, "dist": float(np.linalg.norm(self.P[s] - t))}

    # ---------------- 碰着什么 ----------------
    def touch(self, body):
        """手（名字以 gripper0_ 开头的）碰着它的是哪几步；记录里从 0 数。"""
        names, out = self.d["follow_cap_bodies"].tolist(), set()
        for s, (i, j) in zip(self.d["follow_cap_contact_step"].tolist(), self.d["follow_cap_contact_body"].tolist()):
            for u, v in ((names[i], names[j]), (names[j], names[i])):
                if u.startswith("gripper0_") and v == body:
                    out.add(s + 1)
        return out

    def swing(self, a, b):
        """酒瓶从第 a 行到第 b 行：[竖轴转了几度, 挪了几毫米]。"""
        i = ORDER.index(BOTTLE)
        axis = spun(back(self.OQ[0, i]), np.array([0.0, 0.0, 1.0]))
        u, v = spun(self.OQ[a, i], axis), spun(self.OQ[b, i], axis)
        return [math.degrees(math.atan2(float(np.linalg.norm(np.cross(u, v))), float(u @ v))), 1000 * float(np.linalg.norm(self.O[b, i] - self.O[a, i]))]

    def tilt(self):
        i = ORDER.index(BOTTLE)
        return float(lean(self.OQ[0, i], self.OQ[-1:, i])[0])

    # ---------------- 数成一行 ----------------
    def ended(self):
        """怎么结束的。"""
        n = int(self.stage[-1])
        if self.done[-1] is not None and self.T == self.done[-1] + TAIL:
            return "剧本走完"
        if any(x and x["why"] == "没退开" for x in self.trips):
            return "handback:not_clear"
        if self.who[-1] == 0 and int(((self.who == 0) & (self.stage == n)).sum()) == (240 if self.say[n].startswith("放到") else 300) and self.done[n] is None:
            return "handback:timeout"
        return "max_total_steps" if self.T == CAP else "别的"

    def after(self, x):
        """早走以后：从那一眼看的那一行，到这次移位结束那一行。"""
        t, e = x["eye"]["step"], x["end"]
        z, m, walk = self.P[t:e + 1, 2], self.slack[t:e + 1].tolist(), x["legs"].get("横着走")
        turns = [(u >= 0, v >= 0) for u, v in zip(m, m[1:])]
        lift = x["legs"].get("老抬升")
        fifth = None if walk is None or walk[1] - walk[0] + 1 < 5 else bool(self.slack[walk[0] + 4] >= 0)
        return [x["n"] - 1, 0 if lift is None else lift[1] - lift[0] + 1, 1000 * (float(max(z)) - float(z[0])), min(m), fifth, turns.count((True, False)), turns.count((False, True)), m[-1] >= 0]

    def row(self):
        T, made, held = self.T, [v is not None for v in self.done], [bool(self.true(w)[-1]) for w in self.say]
        trips, over = [x for x in self.trips if x], np.zeros(T + 1, bool)
        for i, o in enumerate(ORDER):
            if o not in self.free:
                over |= (1000 * np.linalg.norm(self.O[:, i] - self.O[0, i], axis=1) >= 20) | (lean(self.OQ[0, i], self.OQ[:, i]) >= 30)
        kept, home = made[0] and held[0], bool(made[0] and trips and trips[0]["arrived"] and trips[0]["dist"] < 0.030)
        shelf, glass, leaves, parts, hands, looks, after = self.touch("wooden_cabinet_1_cabinet_top"), self.touch("wine_bottle_1_main"), [], [], [], [], []
        new = lambda a, b: sum(s in shelf and s - 1 not in shelf for s in range(a + 1, b + 1))
        steps = lambda x, k: x["legs"][k][1] - x["legs"][k][0] + 1 if k in x["legs"] else 0
        for x in trips:
            a, j, eye = x["start"], x["n"] - 1, x["eye"]
            if x["left"]:
                b = a + steps(x, "松手") + steps(x, "往上")
                off = [1000 * float(np.linalg.norm(self.P[s][:2] - self.P[a][:2])) for s in range(a + 1, b + 1)]
                leaves.append([j, x["why"], steps(x, "松手"), steps(x, "往上"), None if x["why"] is None else 1000 * x["rise"], max(off) if off else None, off[-1] if off else None, float(self.d["flat"][a, 4]), None if x["why"] is None else float(self.d["flat"][b, 4])])
                if eye and eye["go"] is not None:
                    looks.append([j, eye["step"], eye["nth"], 1000 * eye["rise"], *((eye["slack"], True) if self.way == "look" else (None, None)), eye["go"]])
                if x["why"] in ENDS[:2]:
                    after.append(self.after(x))
            if x["out"]:
                parts.append([j, [None if k not in x["legs"] else (lambda b, c: [c - b + 1, sum(b <= s <= c for s in glass), *self.swing(b - 1, c)])(*x["legs"][k]) for k in LEGS]])
            d = self.done[j]
            hands.append([j, x["out"], x["left"], x["why"] == "没退开", d in shelf, new(d, x["end"]) if x["out"] else 0])
        d, wait, drawer = self.done[0], None, None
        if self.wait and d is not None and d + self.wait <= T:
            e = d + self.wait
            wait = [d in shelf, new(d, e), sum(d < s <= e for s in glass), *self.swing(d, e)]
        if self.say[0] == PULL and d is not None:
            q, on = self.d["state_fixture_qpos"][:, 0], self.true(PULL)
            drawer = [-1000 * float(q[d]), -1000 * float(q[T]), bool(on[d - 1]) and not bool(on[-1])]
        end = self.ended()
        return [all(made) and all(held), all(made), all(held), made, held, kept, home, kept and home, bool(trips) and not trips[0]["out"], bool(over[-1]), bool(over.any()), self.tilt() < 30, T, end, end == "剧本走完", sum(v[1] == "没退开" for v in leaves), leaves, parts, hands, wait, drawer, looks, after]

    # ---------------- 不是策略发的命令 ----------------
    def worst(self):
        """照公式另算，最多差多少；该是谁发的对不上，算差得很多。"""
        want, far = {}, 0.0
        for x in self.trips:
            for k, (p, q) in enumerate(x["go"] if x else ()):
                want[x["start"] + 1 + k] = p, q, -1.0
        s = 1
        while s <= self.T:
            w, a = self.who[s - 1], s - 1
            while s <= self.T and self.who[s - 1] == w:
                if w == 3 and s not in want or w != 3 and s in want:
                    return 9.0
                if w:
                    p, q, g = want[s] if w == 3 else (self.P[a], self.Q[a], self.cmd[a][6] if w == 7 else -1.0)      # 停满、里面停住：锁在这一段开头那一行
                    far = max(far, float(np.abs(pull(p, q, g, self.P[s - 1], self.Q[s - 1]) - self.cmd[s - 1]).max()))
                s += 1
        return far


def forked(leave, early, rows, e, starts):
    """同一个编号，退开、够 8 就走两支：第一次离开、第一次升够的那一刻 → (岔口一行, None) 或 (None, 为什么没收)。"""
    x = next((x for x in leave.trips if x and x["left"]), None)
    if x is None:
        return None, "没有离开过"
    eye = x["eye"]
    if eye is None:
        return None, "没升够 8 厘米"
    if eye["own"]:
        return None, "S 在同一步自己走完"
    if min(leave.T, early.T) <= eye["step"]:
        return None, "没有下一步"
    text, k = WORDS[leave.say[x["n"]]][0], sum(eye["slack"] >= v for v in (0.0, 0.1, 0.2, 0.3))
    out = {"格": leave.cell, "场景": leave.scene, "起点": e % starts, "编号": e, "种子": SEED + 1000 * leave.scene + e, "第几次交接": x["n"], "指令": text, "目标位置": [float(v) for v in leave.regions[text]["pos_mean"]], "s": x["start"], "t": eye["step"], "升": eye["rise"], "余量": eye["slack"], "档": ("小于 0", "0～0.1", "0.1～0.2", "0.2～0.3", "0.3 以上")[k]}
    for who, r in (("接着抬", leave), ("马上走", early)):
        y, row = next(v for v in r.trips if v and v["start"] == x["start"]), rows[r.way]
        there = y["arrived"]
        here = leave.cell != "drawer_8"
        out[who] = {"文件": f"main/steps/{r.cell}_{r.way}_ep{e:03d}.npz", "移位结束": y["end"], "为什么走完": y["why"], "离起始区域": y["dist"] if there else None, "没有的原因": None if there else "没退开，交还" if y["why"] == "没退开" else "步数到顶，移位还在半路" if row[13] == "max_total_steps" else "收尾的时候移位还在半路",
                    "回来": bool(there and y["dist"] < 0.030), "酒瓶在": row[4][0] if here else "不适用", "歪": r.tilt() if here else "不适用", "整串": row[0], "碰倒": row[9], "步数": r.T, "收尾": row[13], "以后又离开": sum(bool(v and v["left"] and v["n"] > x["n"]) for v in r.trips)}
    return out, None


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files if k != "meta"}


def one(job):
    base, cell, e, regions, starts = job
    R = {w: Run(load(Path(base) / f"main/steps/{cell}_{w}_ep{e:03d}.npz"), cell, w, regions) for w in ARMS}
    rows = {w: r.row() for w, r in R.items()}
    return cell, e, rows, max(r.worst() for r in R.values()), forked(R["leave"], R["early"], rows, e, starts)


# ======================================================================
# 数
# ======================================================================
NAMES = ("整串真的成", "每句报完成", "末帧都成立", "每一句报没报完成", "每一句的末帧", "第一句留得住", "手回得来", "两样都有", "后一句本来就在区里", "碰倒别的，末帧", "碰倒别的，途中", "末帧酒瓶还站着", "几步", "怎么结束的", "走完剧本没有", "没退开交还的", "每次离开", "松手、往上、横着走各段", "每次交接", "等着的 80 步", "抽屉拉开多少", "每次那一眼", "早走以后")
COL = {k: i for i, k in enumerate(NAMES)}
SEVEN = ("整串真的成", "每句报完成", "末帧都成立", "第一句留得住", "手回得来", "两样都有", "碰倒别的，末帧")
TOPS, REST = ("top_1", "top_9", "top_8", "pause_1"), ("drawer_8", "rack_1")
FIVE = {"一": ("整串真的成", TOPS, 10), "二": ("第一句留得住", TOPS, 10), "三": ("手回得来", TOPS, 10), "四": ("整串真的成", REST, -5), "五": ("碰倒别的，末帧", TOPS + REST, 2)}
BINS = ("小于 0", "0～0.1", "0.1～0.2", "0.2～0.3", "0.3 以上")


def quantile(v, a, b):
    """排好序的，第 a/b × (个数 − 1) 个，线性插值。"""
    spot = Fraction(a * (len(v) - 1), b)
    i = spot.numerator // spot.denominator
    part = spot - i
    return v[i] + part * (v[i + 1] - v[i]) if part else v[i]


def interval(cells, pick, starts):
    """cells：[(场景, [(起点, 差)])] → {diff, lo, hi}，精确分数，百分点。"""
    total = None
    for k, g in cells:
        up, many = [0] * starts, [0] * starts
        for s, d in g:
            up[s] += d
            many[s] += 1
        idx = pick[:, SCENES.index(k)]
        mine = [Fraction(x, y) for x, y in zip(np.array(up)[idx].sum(1).tolist(), np.array(many)[idx].sum(1).tolist())]
        total = mine if total is None else [x + y for x, y in zip(total, mine)]
    total.sort()
    c = Fraction(100, len(cells))
    return {"diff": sum(Fraction(sum(d for _, d in g), len(g)) for _, g in cells) * c, "lo": quantile(total, 1, 40) * c, "hi": quantile(total, 39, 40) * c}


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, j) for j in range(min(b, c) + 1)) / 2 ** n)


def flip(g):
    by = {}
    for s, d in g:
        by[s] = by.get(s, 0) + d
    size = sum(abs(v) for v in by.values())
    ways = [0] * (2 * size + 1)
    ways[size] = 1
    for v in filter(None, by.values()):
        new = [0] * len(ways)
        for i, c in enumerate(ways):
            if c:
                new[i + v] += c
                new[i - v] += c
        ways = new
    real = abs(sum(by.values()))
    return Fraction(sum(c for i, c in enumerate(ways) if abs(i - size) >= real), sum(ways))


def compare(D, cells, name, a, b, pick, starts, whole=True):
    """a − b。D：{格: [(编号, {支: 一行})]}。"""
    G = {c: (CELL[c][0], [(e % starts, int(v[a][COL[name]]), int(v[b][COL[name]])) for e, v in D[c]]) for c in cells}
    each = {}
    for c, (k, g) in G.items():
        d, won, lost = [(s, x - y) for s, x, y in g], sum(x > y for _, x, y in g), sum(x < y for _, x, y in g)
        each[c] = {"n": len(g), "a": sum(x for _, x, _ in g), "b": sum(y for *_, y in g), "lost": lost, "won": won, **interval([(k, d)], pick, starts), "p": mcnemar(won, lost), "flip": flip(d)}
    if not whole:
        return each
    return {**{y: sum(v[y] for v in each.values()) for y in ("n", "a", "b", "lost", "won")}, **interval([(k, [(s, x - y) for s, x, y in g]) for k, g in G.values()], pick, starts), "each": each}


def by_group(D, enough, a, b, against, pick, starts):
    """只在看一眼选了走（enough）或者没选走的那一组里算 a − b，别的填零；再数和直接减的差几对。"""
    cells, off, i = [], 0, COL["手回得来"]
    for c in TOPS:
        g = []
        for e, v in D[c]:
            eye = v["look"][COL["每次那一眼"]]
            d = v[a][i] - v[b][i] if eye and eye[0][6] is enough else 0
            off += d != v["look"][i] - v[against][i]
            g.append((e % starts, d))
        cells.append((CELL[c][0], g))
    return {**interval(cells, pick, starts), "不同": off}


def three(v):
    v = sorted(x for x in v if x is not None)
    n = len(v)
    return {"n": n, "中位": float(v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2) if n else None, "最小": float(v[0]) if n else None, "最大": float(v[-1]) if n else None}


def table(D):
    out = {}
    for c, rows in D.items():
        out[c] = {}
        for w in ARMS:
            A = [v[w] for _, v in rows]
            col = lambda k, A=A: [a[COL[k]] for a in A]
            at = lambda k, j, col=col: [h for v in col(k) for h in v if h[0] == j]
            y = {"n": len(A), **{k: sum(map(int, col(k))) for k in (*SEVEN, "碰倒别的，途中", "末帧酒瓶还站着", "后一句本来就在区里", "走完剧本没有", "没退开交还的")}, "步数": three(col("几步")), "提前结束": three([a[COL["几步"]] for a in A if not a[COL["走完剧本没有"]]]), "怎么结束": {k: col("怎么结束的").count(k) for k in set(col("怎么结束的"))}}
            for i in range(len(CELL[c][1])):
                y[f"第 {i + 1} 句"] = {"报完成": sum(v[i] for v in col("每一句报没报完成")), "末帧成立": sum(v[i] for v in col("每一句的末帧"))}
            for j in range(len(CELL[c][1]) - 1):
                H, L, G, B = at("每次交接", j), at("每次离开", j), at("每次那一眼", j), at("早走以后", j)
                z = {"报完成": len(H)}
                for k, name in ((1, "在区外"), (2, "离开"), (3, "交还"), (4, "报完成那一步手碰着上层抽屉")):
                    z[name] = sum(1 for h in H if h[k])
                z["以后新碰 次"], z["以后新碰 局"] = sum(h[5] for h in H), sum(1 for h in H if h[5])
                for k in ENDS:
                    z[f"走完：{k}"] = sum(1 for v in L if v[1] == k)
                z["走到一半"], z["松手 局"], z["松手 步"], z["往上 步"] = sum(1 for v in L if v[1] is None), sum(1 for v in L if v[2]), three([v[2] or None for v in L]), three([v[3] or None for v in L])
                for head, g in (("", [v for v in L if v[1] != "没退开"]), ("没退开的 ", [v for v in L if v[1] == "没退开"])):
                    for k, name in ((4, "升"), (5, "最远偏"), (6, "净移"), (7, "关节 4 离开前"), (8, "关节 4 离开后")):
                        z[head + name] = three([v[k] for v in g])
                for k, name in enumerate(LEGS):
                    g = [p[1][k] for p in at("松手、往上、横着走各段", j) if p[1][k] is not None]
                    z[name] = {"局": len(g), "步": three([v[0] for v in g]), "碰酒瓶 步": sum(v[1] for v in g), "碰酒瓶 局": sum(1 for v in g if v[1]), "歪": three([v[2] for v in g]), "挪": three([v[3] for v in g])}
                z["那一眼"] = {"局": len(G), "往上第几步": three([v[2] for v in G]), "升": three([v[3] for v in G]), "余量": three([v[4] for v in G]), "读不到": sum(1 for v in G if v[5] is False), "选了走": sum(1 for v in G if v[6])}
                z["早走以后"] = {"局": len(B), "要先抬 局": sum(1 for v in B if v[1]), "又往上": three([v[2] for v in B if v[1] == 0]), "余量最小": three([v[3] for v in B]), "第 5 步在里侧": [v[4] for v in B].count(True), "第 5 步在外侧": [v[4] for v in B].count(False), "不满 5 步": [v[4] for v in B].count(None), "里到外 局": sum(1 for v in B if v[5]), "外到里 局": sum(1 for v in B if v[6]), "末了在里侧": sum(1 for v in B if v[7])}
                y[f"第 {j + 1} 次交接"] = z
            W, S = [v for v in col("等着的 80 步") if v], [v for v in col("抽屉拉开多少") if v]
            if W:
                y["等着的 80 步"] = {"局": len(W), "报完成那一步手碰着上层抽屉": sum(1 for v in W if v[0]), "新碰 次": sum(v[1] for v in W), "碰酒瓶 步": sum(v[2] for v in W), "碰酒瓶 局": sum(1 for v in W if v[2]), "歪": three([v[3] for v in W]), "挪": three([v[4] for v in W])}
            if S:
                y["上层抽屉"] = {"局": len(S), "报完成时拉开": three([v[0] for v in S]), "末帧拉开": three([v[1] for v in S]), "又不算开着了": sum(1 for v in S if v[2])}
            out[c][w] = y
        i, whole = COL["几步"], COL["走完剧本没有"]
        out[c]["多花几步"] = {w: three([v[w][i] - v["now"][i] for _, v in rows if v[w][whole] and v["now"][whole]]) for w in ("leave", "early", "look")}
    return out


def divided(F):
    """照余量分档。"""
    out = {}
    for c in (*CELL, "柜顶 4 格"):
        out[c] = {}
        for b in BINS:
            g = [f for f in F if f["档"] == b and (f["格"] == c or c == "柜顶 4 格" and f["格"] in TOPS)]
            y = {"岔口": len(g)}
            for name, k in (("手", "回来"), ("整串", "整串"), ("酒瓶", "酒瓶在")):
                v = [(f["马上走"][k], f["接着抬"][k]) for f in g]
                y[name] = None if c == "drawer_8" and name == "酒瓶" else {t: v.count(u) for t, u in (("两支都", (True, True)), ("都没", (False, False)), ("只有马上走", (True, False)), ("只有接着抬", (False, True)))}
            out[c][b] = y
    return out


def bets(F, ok, early):
    """双方预测逐条 → {名字: 对不对}。"""
    B = {"Claude": ((38, 55), (30, 43), (20, 34), (0, 8), (-12, -5), (20, 34), (22, 36), (-8, 10)), "Astra": ((31, 46), (30, 43), (13, 25), (-1, 8), (-9, -3), (15, 30), (15, 28), (-13, 5))}
    out = {}
    for who, v in B.items():
        for n, ((a, b), i) in enumerate(zip(v, "一二三四五六七八"), 1):
            d = early["三"]["diff"] if i == "八" else F[i]["diff"]
            out[f"预测 {who} {n}"] = (i == "八" or ok[i]) and a <= d <= b
    return out


def chosen(ok, early_ok, halt):
    """照设计第 5 节写死的次序 → 提议哪一支，或者 None。"""
    if not all(ok[i] for i in FIVE):
        return None
    if ok["六"] or not all(early_ok.values()):
        return None if halt["look"] else "look"
    return None if halt["early"] else "early"


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return [x.numerator, x.denominator] if isinstance(x, Fraction) else x.item() if isinstance(x, np.generic) else x


def everything(D, F, lack, pick, starts):
    """→ {名字: 数}。"""
    over = lambda v, i: bool(v["hi"] < FIVE[i][2] if i == "五" else v["lo"] > (FIVE[i][2] if i in FIVE else 5))
    tests = {i: compare(D, cells, name, "look", "now", pick, starts) for i, (name, cells, _) in FIVE.items()}
    tests |= {i: compare(D, TOPS, "手回得来", "look", b, pick, starts) for i, b in (("六", "early"), ("七", "leave"))}
    early = {i: compare(D, cells, name, "early", "now", pick, starts) for i, (name, cells, _) in FIVE.items()}
    ok, early_ok = {i: over(v, i) for i, v in tests.items()}, {i: over(v, i) for i, v in early.items()}
    each = {f"{a} − {b}": {k: compare(D, tuple(CELL), k, a, b, pick, starts, False) for k in SEVEN} for a, b in (("look", "now"), ("early", "now"), ("leave", "now"), ("look", "early"), ("look", "leave"), ("early", "leave"))}
    halt = {w: sorted(c for c in CELL if each[f"{w} − now"]["整串真的成"][c]["diff"] <= -8) for w in ("look", "early")}
    flat = {}

    def put(head, v):
        for k, x in v.items():
            put(f"{head} {k}", x) if isinstance(x, dict) else flat.__setitem__(f"{head} {k}", x)
    put("T", {"tests": tests, "ok": ok, "early": early, "early_ok": early_ok, "grouped": {"六": by_group(D, False, "leave", "early", "early", pick, starts), "七": by_group(D, True, "early", "leave", "leave", pick, starts)}, "halt": halt, "each": each, "cells": table(D), "bins": divided(F),
              "forks": {c: {"收了": sum(f["格"] == c for f in F), **{k: lack.count((c, k)) for k in ("没有离开过", "没升够 8 厘米", "S 在同一步自己走完", "没有下一步")}} for c in CELL}})
    return flat | {"T 提议": chosen(ok, early_ok, halt)} | bets(tests, ok, early)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("--regions", default="data/cerebel/start_regions.json")
    ap.add_argument("--many", type=int, default=200)
    ap.add_argument("--starts", type=int, default=50)
    ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()
    regions = json.loads(Path(a.regions).read_text())["instructions"]
    with Pool(a.jobs) as pool:
        got = pool.map(one, [(a.base, c, e, regions, a.starts) for c in CELL for e in range(a.many)], chunksize=4)
    D, arms, F, lack, worst = {c: [] for c in CELL}, {}, [], [], 0.0
    for c, e, rows, far, (f, why) in got:
        D[c].append((e, rows))
        arms |= {f"{c} {w} {e}": row for w, row in rows.items()}
        worst = max(worst, far)
        F += [f] if f else []
        lack += [] if f else [(c, why)]
    pick = np.random.default_rng(20271231).integers(0, a.starts, (a.draws, 6, a.starts))
    print(json.dumps(plain({"数": everything(D, F, lack, pick, a.starts), "支": arms, "岔口": F, "命令差": worst}), ensure_ascii=False))


if __name__ == "__main__":
    main()
