"""放完先退开（S）：另写的一份重算，和 evaluation/leave_stats.py 分开写，不导入 cerebel，转动自己写，只用 numpy 和标准库。

    python scripts/gen2_leave_recount.py runs/gen2_leave --regions data/cerebel/start_regions.json
从乙的逐步记录重新数每一局的每一项，再算报表里的每一个数；不是策略发的命令也照公式另算，只查差多少。
看的是哪几列：状态、谓词、谁发的、第几句（stage）、碰着什么。记下来的阶段、z0、每次移位那一行、中间层报的事，一概不用：什么时候开始移位、松手几步、离开几步、升多少、老四段走到哪一段，都从状态自己推。
结果印成一行 JSON：{"数", "支", "命令差"}。
"""
import argparse
import json
import math
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import numpy as np

BOWL, CHEESE, BOTTLE, PLATE = ORDER = ("akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1")
TEXT = {"放到炉子": "put the bowl on the stove", "放到盘子": "put the bowl on the plate", "把酒瓶放到柜顶": "put the wine bottle on top of the cabinet", "打开炉子": "turn on the stove", "打开上层抽屉": "open the top drawer of the cabinet", "把碗放进上层抽屉": "put the bowl in the top drawer of the cabinet", "把酒瓶放到酒架": "put the wine bottle on the rack"}
COL = {"放到炉子": ("follow_pred", 0), "把酒瓶放到柜顶": ("follow_pred", 1), "放到盘子": ("follow_pred", 4), "打开炉子": ("follow_pred", 5), "打开上层抽屉": ("leave_pred", 0), "把碗放进上层抽屉": ("leave_pred", 1), "把酒瓶放到酒架": ("leave_pred", 2)}
UPTOP = "把酒瓶放到柜顶"
CELL = {                                                            # 格: (场景, 依次说的话, 碰倒不看的, 报做完以后等几步)
    "top_1": (1, (UPTOP, "放到炉子"), {BOTTLE, BOWL}, 0), "top_9": (9, (UPTOP, "放到盘子"), {BOTTLE, BOWL, PLATE}, 0), "top_8": (8, (UPTOP, "打开炉子"), {BOTTLE}, 0), "pause_1": (2, (UPTOP, "放到炉子"), {BOTTLE, BOWL}, 80),
    "drawer_8": (3, ("打开上层抽屉", "把碗放进上层抽屉", "打开炉子"), {BOWL}, 0), "rack_1": (10, ("把酒瓶放到酒架", "放到炉子"), {BOTTLE, BOWL}, 0)}
SCENES = (1, 2, 3, 8, 9, 10)
RAISE = {"now": None, "leave": 0.10, "open": 0.0, "half": 0.06}     # 真的升多少：None = 关着，0 = 只松手
WAYS = {k: ("now", "leave", "open", "half") if k == "top_1" else ("now", "leave") for k in CELL}
TRIGGER, NEAR, ENOUGH, WIDE, LET, LONG = 0.10, 0.005, 0.05, 0.07, 15, 30
TAIL, CAP, TEN = 20, 980, 10


# ======================================================================
# 转动
# ======================================================================
def times(a, b):
    x, y, z, w = a
    p, q, r, s = b
    return np.array([w * p + x * s + y * r - z * q, w * q - x * r + y * s + z * p, w * r + x * q - y * p + z * s, w * s - x * p - y * q - z * r])


unit = lambda q: np.asarray(q, float) / np.linalg.norm(q)
back = lambda q: unit(q) * [-1, -1, -1, 1]


def turn(q0, q):
    """从 q 到 q0 的转动向量（xyzw，世界系）。"""
    d = times(unit(q0), back(q))
    d = d if d[3] >= 0 else -d
    n = float(np.linalg.norm(d[:3]))
    return d[:3] * (2 * math.atan2(n, d[3]) / n if n > 1e-12 else 2.0)


def spun(q, v):
    """把向量 v 转过去。"""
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
        self.d, self.way, self.regions = d, way, regions
        self.scene, self.say, self.free, self.wait = CELL[cell]
        self.P, self.Q, self.O, self.OQ = d["state_eef_pos"], d["state_eef_quat"], d["state_obj_pos"], d["state_obj_quat"]
        g = d["state_gripper_qpos"]
        self.wide, self.cmd, self.who, self.stage = g[:, 0] - g[:, 1], d["action_cmd"], d["follow_who"].astype(int), d["stage"].astype(int)
        self.T = len(self.cmd)
        self.done = [self.finished(n) for n in range(len(self.say))]
        self.trips = [self.trip(n) for n in range(1, len(self.say))]

    def true(self, word):
        k, i = COL[word]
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
    def trip(self, n):
        """说第 n 句那一刻起的移位 → None = 没说到；不然 {start 从第几行起, out 在不在区外, 各段是第几步到第几步, …}。每一步该去哪也记着。"""
        d = self.done[n - 1]
        if d is None or d + self.wait > self.T:
            return None
        a, r = d + self.wait, self.regions[TEXT[self.say[n]]]
        t = np.array(r["pos_mean"], float)
        x = {"n": n, "start": a, "out": bool(np.linalg.norm(self.P[a] - t) > max(3.0 * r["rms_radius"], 0.03)), "left": False, "lost": False, "legs": {}, "go": [], "rise": None, "end": a, "arrived": False}
        if not x["out"]:
            return x
        s, p, q, up = a, self.P[a].copy(), self.Q[a], RAISE[self.way]
        if up is not None and p[2] + TRIGGER > t[2] and (self.wide[a] < WIDE or up > 0):
            x["left"] = True
            if self.wide[a] < WIDE:                                 # 松手
                n_ = min(LET, self.T - s)
                x["legs"]["松手"], x["go"], s = (s + 1, s + n_), [(p, q)] * n_, s + n_
                if n_ < LET:
                    return x | {"end": s}
            if up:                                                  # 往上
                b, to = s, np.r_[p[:2], p[2] + up]
                while s < self.T:
                    s += 1
                    x["go"].append((to, q))
                    rise = float(self.P[s][2] - p[2])
                    if rise >= up - NEAR or s - b == LONG:
                        x["rise"] = rise
                        break
                x["legs"]["往上"] = (b + 1, s)
                if x["rise"] is None or x["rise"] < ENOUGH:
                    return x | {"end": s, "lost": x["rise"] is not None}
        # 老四段，从此刻的位姿起
        p, q, top = self.P[s].copy(), self.Q[s], max(self.P[s][2], t[2])
        goals = [("老抬升", np.r_[p[:2], top], q), ("横着走", np.r_[t[:2], top], q), ("下降", t, q), ("转手", t, r["quat_mean_xyzw"])]
        for k, (name, g, gq) in enumerate(goals):
            near = lambda i, k=k, g=g, gq=gq: abs(self.P[i][2] - g[2]) < 0.005 if k in (0, 2) else np.linalg.norm(self.P[i][:2] - g[:2]) < 0.005 if k == 1 else np.linalg.norm(turn(gq, self.Q[i])) < math.radians(2.0)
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
        names = self.d["follow_cap_bodies"].tolist()
        out = set()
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

    # ---------------- 数成一行 ----------------
    def ended(self):
        """怎么结束的。"""
        last, n = self.who[-1], int(self.stage[-1])
        if self.done[-1] is not None and self.T == self.done[-1] + TAIL:
            return "剧本走完"
        if any(x and x["lost"] for x in self.trips):
            return "handback:not_clear"
        if last == 0 and int(((self.who == 0) & (self.stage == n)).sum()) == (240 if self.say[n].startswith("放到") else 300) and self.done[n] is None:
            return "handback:timeout"
        return "max_total_steps" if self.T == CAP else "别的"

    def row(self):
        T, made, held = self.T, [v is not None for v in self.done], [bool(self.true(w)[-1]) for w in self.say]
        trips, over = [x for x in self.trips if x], np.zeros(T + 1, bool)
        for i, o in enumerate(ORDER):
            if o not in self.free:
                over |= (1000 * np.linalg.norm(self.O[:, i] - self.O[0, i], axis=1) >= 20) | (lean(self.OQ[0, i], self.OQ[:, i]) >= 30)
        kept, home = made[0] and held[0], bool(made[0] and trips and trips[0]["arrived"] and trips[0]["dist"] < 0.030)
        shelf, glass, leaves, parts, hands = self.touch("wooden_cabinet_1_cabinet_top"), self.touch("wine_bottle_1_main"), [], [], []
        new = lambda a, b: sum(s in shelf and s - 1 not in shelf for s in range(a + 1, b + 1))
        steps = lambda x, k: x["legs"][k][1] - x["legs"][k][0] + 1 if k in x["legs"] else 0
        for x in trips:
            a, j = x["start"], x["n"] - 1
            if x["left"]:
                b = a + steps(x, "松手") + steps(x, "往上")
                off = [1000 * float(np.linalg.norm(self.P[s][:2] - self.P[a][:2])) for s in range(a + 1, b + 1)]
                rise, up = x["rise"], RAISE[self.way]
                kind = None if rise is None else "没退开" if rise < ENOUGH else "差 5 毫米以内" if rise >= up - NEAR else "满步数，升够 5 厘米"
                leaves.append([j, kind, steps(x, "松手"), steps(x, "往上"), None if rise is None else 1000 * rise, max(off) if off else None, off[-1] if off else None, float(self.d["flat"][a, 4]), None if rise is None else float(self.d["flat"][b, 4])])
            if x["out"]:
                parts.append([j, [None if k not in x["legs"] else (lambda b, c: [c - b + 1, sum(b <= s <= c for s in glass), *self.swing(b - 1, c)])(*x["legs"][k]) for k in ("松手", "往上", "老抬升", "横着走")]])
            d = self.done[j]
            hands.append([j, x["out"], x["left"], x["lost"], d in shelf, new(d, x["end"]) if x["out"] else 0])
        d, wait, drawer = self.done[0], None, None
        if self.wait and d is not None and d + self.wait <= T:
            e = d + self.wait
            wait = [d in shelf, new(d, e), sum(d < s <= e for s in glass), *self.swing(d, e)]
        if self.say[0] == "打开上层抽屉" and d is not None:
            q, on = self.d["state_fixture_qpos"][:, 0], self.true("打开上层抽屉")
            drawer = [-1000 * float(q[d]), -1000 * float(q[T]), bool(on[d - 1]) and not bool(on[-1])]
        i = ORDER.index(BOTTLE)
        end = self.ended()
        return [all(made) and all(held), all(made), all(held), made, held, kept, home, kept and home, bool(trips) and not trips[0]["out"], bool(over[-1]), bool(over.any()), bool(lean(self.OQ[0, i], self.OQ[-1:, i])[0] < 30), T, end, end == "剧本走完", sum(v[1] == "没退开" for v in leaves), leaves, parts, hands, wait, drawer]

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


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files if k != "meta"}


def one(job):
    base, cell, e, regions = job
    out = {}
    for way in WAYS[cell]:
        r = Run(load(Path(base) / f"main/steps/{cell}_{way}_ep{e:03d}.npz"), cell, way, regions)
        out[way] = r.row(), r.worst()
    return cell, e, out


# ======================================================================
# 数
# ======================================================================
NAMES = ("整串真的成", "每句报完成", "末帧都成立", "每一句报没报完成", "每一句的末帧", "第一句留得住", "手回得来", "两样都有", "后一句本来就在区里", "碰倒别的，末帧", "碰倒别的，途中", "末帧酒瓶还站着", "几步", "怎么结束的", "走完剧本没有", "没退开交还的", "每次离开", "松手、往上、横着走各段", "每次交接", "等着的 80 步", "抽屉拉开多少")
AT = {k: i for i, k in enumerate(NAMES)}
SEVEN = ("整串真的成", "每句报完成", "末帧都成立", "第一句留得住", "手回得来", "两样都有", "碰倒别的，末帧")
TOPS, REST = ("top_1", "top_9", "top_8", "pause_1"), ("drawer_8", "rack_1")
FIVE = {"一": ("整串真的成", TOPS), "二": ("第一句留得住", TOPS), "三": ("手回得来", TOPS), "四": ("整串真的成", REST), "五": ("碰倒别的，末帧", TOPS + REST)}


def quantile(v, a, b):
    """排好序的，第 a/b × (个数 − 1) 个，线性插值。"""
    spot = Fraction(a * (len(v) - 1), b)
    i = spot.numerator // spot.denominator
    part = spot - i
    return v[i] + part * (v[i + 1] - v[i]) if part else v[i]


def interval(cells, pick, starts):
    """cells：[(场景, [(起点, 差)])] → (差, 下端, 上端)，精确分数，百分点。"""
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
    return sum(Fraction(sum(d for _, d in g), len(g)) for _, g in cells) * c, quantile(total, 1, 40) * c, quantile(total, 39, 40) * c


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
    for v in by.values():
        if v:
            new = [0] * len(ways)
            for i, c in enumerate(ways):
                if c:
                    new[i + v] += c
                    new[i - v] += c
            ways = new
    real = abs(sum(by.values()))
    return Fraction(sum(c for i, c in enumerate(ways) if abs(i - size) >= real), sum(ways))


def compare(D, cells, name, pick, starts, a="leave", b="now"):
    """a − b。D：{格: [(编号, {支: 一行})]}。"""
    G = {c: (CELL[c][0], [(e % starts, int(v[a][AT[name]]), int(v[b][AT[name]])) for e, v in D[c]]) for c in cells}
    each = {}
    for c, (k, g) in G.items():
        d, won, lost = [(s, x - y) for s, x, y in g], sum(x > y for _, x, y in g), sum(x < y for _, x, y in g)
        diff, lo, hi = interval([(k, d)], pick, starts)
        each[c] = {"n": len(g), "a": sum(x for _, x, _ in g), "b": sum(y for *_, y in g), "lost": lost, "won": won, "diff": diff, "lo": lo, "hi": hi, "p": mcnemar(won, lost), "flip": flip(d)}
    diff, lo, hi = interval([(k, [(s, x - y) for s, x, y in g]) for k, g in G.values()], pick, starts)
    return {**{y: sum(v[y] for v in each.values()) for y in ("n", "a", "b", "lost", "won")}, "diff": diff, "lo": lo, "hi": hi, "each": each}


def three(v):
    v = sorted(x for x in v if x is not None)
    n = len(v)
    return {"n": n, "中位": float(v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2) if n else None, "最小": float(v[0]) if n else None, "最大": float(v[-1]) if n else None}


def table(D):
    out = {}
    for c, rows in D.items():
        out[c] = {}
        for w in WAYS[c]:
            A = [v[w] for _, v in rows]
            col = lambda k, A=A: [a[AT[k]] for a in A]
            y = {"n": len(A), **{k: sum(map(int, col(k))) for k in (*SEVEN, "碰倒别的，途中", "末帧酒瓶还站着", "后一句本来就在区里", "走完剧本没有", "没退开交还的")}, "步数": three(col("几步")), "提前结束": three([a[AT["几步"]] for a in A if not a[AT["走完剧本没有"]]]), "怎么结束": {k: col("怎么结束的").count(k) for k in set(col("怎么结束的"))}}
            for i in range(len(CELL[c][1])):
                y[f"第 {i + 1} 句"] = {"报完成": sum(v[i] for v in col("每一句报没报完成")), "末帧成立": sum(v[i] for v in col("每一句的末帧"))}
            for j in range(len(CELL[c][1]) - 1):
                H, L = [h for v in col("每次交接") for h in v if h[0] == j], [h for v in col("每次离开") for h in v if h[0] == j]
                z = {"报完成": len(H)}
                for k, name in ((1, "在区外"), (2, "离开"), (3, "交还"), (4, "报完成那一步手碰着上层抽屉")):
                    z[name] = sum(1 for h in H if h[k])
                z["以后新碰 次"], z["以后新碰 局"] = sum(h[5] for h in H), sum(1 for h in H if h[5])
                for k in ("差 5 毫米以内", "满步数，升够 5 厘米", "没退开"):
                    z[k] = sum(1 for v in L if v[1] == k)
                z["松手 局"], z["松手 步"], z["往上 步"] = sum(1 for v in L if v[2]), three([v[2] or None for v in L]), three([v[3] or None for v in L])
                for head, g in (("", [v for v in L if v[1] != "没退开"]), ("没退开的 ", [v for v in L if v[1] == "没退开"])):
                    for k, name in ((4, "升"), (5, "最远偏"), (6, "净移"), (7, "关节 4 离开前"), (8, "关节 4 离开后")):
                        z[head + name] = three([v[k] for v in g])
                for k, name in enumerate(("松手", "往上", "老抬升", "横着走")):
                    g = [p[1][k] for v in col("松手、往上、横着走各段") for p in v if p[0] == j and p[1][k] is not None]
                    z[name] = {"局": len(g), "步": three([v[0] for v in g]), "碰酒瓶 步": sum(v[1] for v in g), "碰酒瓶 局": sum(1 for v in g if v[1]), "歪": three([v[2] for v in g]), "挪": three([v[3] for v in g])}
                y[f"第 {j + 1} 次交接"] = z
            W, S = [v for v in col("等着的 80 步") if v], [v for v in col("抽屉拉开多少") if v]
            if W:
                y["等着的 80 步"] = {"局": len(W), "报完成那一步手碰着上层抽屉": sum(1 for v in W if v[0]), "新碰 次": sum(v[1] for v in W), "碰酒瓶 步": sum(v[2] for v in W), "碰酒瓶 局": sum(1 for v in W if v[2]), "歪": three([v[3] for v in W]), "挪": three([v[4] for v in W])}
            if S:
                y["上层抽屉"] = {"局": len(S), "报完成时拉开": three([v[0] for v in S]), "末帧拉开": three([v[1] for v in S]), "又不算开着了": sum(1 for v in S if v[2])}
            out[c][w] = y
        i, whole = AT["几步"], AT["走完剧本没有"]
        out[c]["多花几步"] = three([v["leave"][i] - v["now"][i] for _, v in rows if v["leave"][whole] and v["now"][whole]])
    return out


def bets(F, ok, sides):
    """双方预测逐条 → {名字: 对不对}。"""
    B = {"Claude": ((1, "28", "50"), (1, "20", "40"), (1, "12", "42"), (1, "-2.5", "5"), (1, "-12", "-2")), "Astra": ((1, "18", "37"), (1, "23", "41"), (1, "13", "32"), (0, "-8", "1"), (1, "-10", "-2.5"))}
    out = {f"预测 {who} {n}": ok[i] == bool(want) and Fraction(a) <= F[i]["diff"] <= Fraction(b) for who, v in B.items() for n, ((want, a, b), i) in enumerate(zip(v, "一二三四五"), 1)}
    let, low = sides["open − now"]["第一句留得住"]["diff"], sides["leave − half"]["第一句留得住"]["diff"]
    return out | {"预测 Claude 6": 0 <= let <= 10, "预测 Claude 7": 3 <= low <= 15, "预测 Astra 6": 2 <= let <= 12, "预测 Astra 7": 2 <= low <= 12}


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return [x.numerator, x.denominator] if isinstance(x, Fraction) else x.item() if isinstance(x, np.generic) else x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("--regions", default="data/cerebel/start_regions.json")
    ap.add_argument("--first", type=int, default=600)
    ap.add_argument("--many", type=int, default=200)
    ap.add_argument("--starts", type=int, default=50)
    ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()
    regions = json.loads(Path(a.regions).read_text())["instructions"]
    jobs = [(a.base, c, e, regions) for c in CELL for e in range(a.first, a.first + a.many)]
    with Pool(a.jobs) as pool:
        got = pool.map(one, jobs, chunksize=4)
    D, arms, worst = {c: [] for c in CELL}, {}, 0.0
    for c, e, out in got:
        D[c].append((e, {w: v[0] for w, v in out.items()}))
        for w, (row, far) in out.items():
            arms[f"{c} {w} {e}"], worst = row, max(worst, far)
    pick = np.random.default_rng(20271230).integers(0, a.starts, (a.draws, 6, a.starts))
    F = {i: compare(D, cells, name, pick, a.starts) for i, (name, cells) in FIVE.items()}
    ok = {i: bool(v["hi"] < 2 if i == "五" else v["lo"] > (-5 if i == "四" else 10)) for i, v in F.items()}
    each = {k: compare(D, tuple(CELL), k, pick, a.starts)["each"] for k in SEVEN}
    sides = {}
    for x, y in (("open", "now"), ("half", "now"), ("leave", "open"), ("leave", "half")):
        sides[f"{x} − {y}"] = {}
        for k in SEVEN:
            v = compare(D, ("top_1",), k, pick, a.starts, x, y)
            sides[f"{x} − {y}"][k] = {**{z: v[z] for z in v if z != "each"}, "p": v["each"]["top_1"]["p"], "flip": v["each"]["top_1"]["flip"]}
    flat = {}

    def put(head, v):
        for k, x in v.items():
            put(f"{head} {k}", x) if isinstance(x, dict) else flat.__setitem__(f"{head} {k}", x)
    put("S", {"tests": F, "ok": ok, "each": each, "sides": sides, "cells": table(D)})
    flat["S halt"] = sorted(c for c in CELL if each["整串真的成"][c]["diff"] <= -8)
    print(json.dumps(plain({"数": flat | bets(F, ok, sides), "支": arms, "命令差": worst}), ensure_ascii=False))


if __name__ == "__main__":
    main()
