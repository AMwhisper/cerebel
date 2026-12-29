"""接进流程（R）：另写的一份重算，和 evaluation/inflow_stats.py 分开写，不导入 cerebel，转动自己写。

    python scripts/gen2_inflow_recount.py runs/gen2_inflow --regions data/cerebel/start_regions.json
从乙的逐步记录（状态、整口动作、谓词、接触）重新数每一局的每一项，再算报表里的每一个数；停住、移位的命令也照公式另算，只查差多少。
看的是哪几列：状态、谓词、整口动作、谁发的、第几句（stage）、碰着什么；中间层自己报的事一概不用。结果印成一行 JSON：{"数", "支", "命令差"}。
"""
import argparse
import json
import math
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import numpy as np

BOWL, CHEESE, BOTTLE, PLATE = "akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"
ORDER = (BOWL, CHEESE, BOTTLE, PLATE)
NAME = {BOWL: "碗", CHEESE: "奶酪", BOTTLE: "酒瓶", PLATE: "盘子", "炉": "炉口", "柜": "柜顶"}
SITE = {"炉": (4, 5), "柜": (0, 1, 2, 3)}                           # 标记点在 state_site_pos 里的行，第一行是参考点
COL = {"放到炉子": 0, "把酒瓶放到柜顶": 1, "放到柜顶": 2, "把奶酪放进碗里": 3, "放到盘子": 4, "打开炉子": 5}      # follow_pred 的列
TEXT = {"放到炉子": "put the bowl on the stove", "把酒瓶放到柜顶": "put the wine bottle on top of the cabinet", "放到柜顶": "put the bowl on top of the cabinet", "把奶酪放进碗里": "put the cream cheese in the bowl", "放到盘子": "put the bowl on the plate", "打开炉子": "turn on the stove"}
# 每句：要抓的、目的地、两个老地方（毫米）、两个老高度（毫米）
H = {BOWL: 898.2, CHEESE: 908.9, BOTTLE: 898.7, PLATE: 902.3, "柜": 1126.5, "炉": 905.0}
ROW = {"放到炉子": (BOWL, "炉", (-89.64, -0.62), (-260.24, 210.23)), "把酒瓶放到柜顶": (BOTTLE, "柜", (-200.37, -49.06), (25.98, -255.14)), "把奶酪放进碗里": (CHEESE, BOWL, (-49.70, 130.59), (-85.62, 1.56)), "放到盘子": (BOWL, PLATE, (-90.76, -0.09), (48.57, -19.22)), "放到柜顶": (BOWL, "柜", (-88.23, -0.20), (26.66, -255.09))}
ONE = {1: "放到炉子", 2: "把酒瓶放到柜顶", 7: "把奶酪放进碗里", 9: "放到盘子"}
FREE = {1: {BOWL}, 2: {BOTTLE}, 7: {CHEESE, BOWL}, 9: {BOWL, PLATE}}
WAIT, HOLD, TAIL, CAP = 80, 80, 20, 980
SCENES = (1, 2, 7, 9)


def cells():
    """{(批, 格): (场景, 依次做的话, 哪几句要报完成, 碰倒不看的, 按停的办法, 滑：(什么时候, 哪样, 看第几句的哪个记号))}。换的那格，依次做的话里放到炉子以后是放到盘子。"""
    out = {}
    pick = lambda w: ("拿起碗", f"放到{w}", "打开炉子")
    for k, w in ((1, "炉子"), (5, "柜顶"), (9, "盘子")):
        free = {BOWL, PLATE} if k == 9 else {BOWL}
        out["calm", f"wait_{k}"] = (1, pick(w), (1,), free, None, None)
        out["moved", f"start_{k}"] = (1, pick(w), (1,), free, None, ("start",))
    swap, a, b = ("拿起碗", "放到炉子", "放到盘子", "打开炉子"), ("把酒瓶放到柜顶", "放到炉子"), ("放到盘子", "把酒瓶放到柜顶")
    out["moved", "wait_9"] = (9, pick("盘子"), (1,), {BOWL, PLATE}, None, ("wait", PLATE, None))
    for batch, z in (("calm", (None, None, None)), ("moved", (("stop", PLATE, (1, "open")), ("lift", BOWL, (1, "shut")), ("lift", BOTTLE, (1, "shut"))))):
        out[batch, "swap_9"] = (9, swap, (2,), {BOWL, PLATE}, "swap", z[0])
        out[batch, "chain_2_1"] = (1, a, (0, 1), {BOTTLE, BOWL}, None, z[1])
        out[batch, "chain_9_2"] = (2, b, (0, 1), {BOWL, PLATE, BOTTLE}, None, z[2])
    for batch, how, ks in (("calm", "near", (1, 7)), ("calm", "held", (9,)), ("moved", "far", (1, 2, 7)), ("moved", "held", (7, 9)), ("moved", "near", (1, 2, 7))):
        for k in ks:
            thing, goal, *_ = ROW[ONE[k]]
            z = None if batch == "calm" else ("stop", goal, (0, "let")) if how == "held" else ("stop", thing, (0, "shut"))
            out[batch, f"{how}_{k}"] = (k, (ONE[k],), (0,), FREE[k], how, z)
    return out


CELL = cells()
CALM = ["wait_1", "wait_5", "wait_9", "swap_9", "chain_2_1", "chain_9_2", "near_1", "near_7", "held_9"]
MOVED = ["start_1", "start_5", "start_9", "wait_9", "swap_9", "chain_2_1", "chain_9_2", "far_1", "far_2", "far_7", "held_7", "held_9", "near_1", "near_2", "near_7"]
ALL = [("calm", c) for c in CALM] + [("moved", c) for c in MOVED]
mv = lambda *c: [("moved", x) for x in c]
GROUP = {"一": ALL[:9], "二甲": mv("start_1", "start_5", "start_9"), "二乙": mv("wait_9", "swap_9"), "三": mv("chain_2_1", "chain_9_2"), "四甲": mv("far_1", "far_2", "far_7"), "四乙": mv("held_7", "held_9"), "五": ALL, "六": mv("near_1", "near_2", "near_7")}


# ======================================================================
# 转动
# ======================================================================
def times(a, b):
    x, y, z, w = a
    p, q, r, s = b
    return np.array([w * p + x * s + y * r - z * q, w * q - x * r + y * s + z * p, w * r + x * q - y * p + z * s, w * s - x * p - y * q - z * r])


def turn(q0, q):
    """从 q 到 q0 的转动向量（xyzw，世界系）。"""
    d = times(np.asarray(q0, float) / np.linalg.norm(q0), np.asarray(q, float) / np.linalg.norm(q) * [-1, -1, -1, 1])
    d = d if d[3] >= 0 else -d
    n = float(np.linalg.norm(d[:3]))
    return d[:3] * (2 * math.atan2(n, d[3]) / n if n > 1e-12 else 2.0)


def pull(p0, q0, g, p, q):
    cap = lambda v, m: v if np.linalg.norm(v) <= m else v * m / np.linalg.norm(v)
    return np.r_[cap(np.asarray(p0) - p, 0.05) / 0.05, cap(turn(q0, q), 0.5) / 0.5, g]


def lean(q0, Q):
    """原来朝上的那条轴，每一帧歪了几度。"""
    up = lambda q: np.stack([2 * (q[..., 0] * q[..., 2] - q[..., 1] * q[..., 3]), 2 * (q[..., 1] * q[..., 2] + q[..., 0] * q[..., 3]), 1 - 2 * (q[..., 0] ** 2 + q[..., 1] ** 2)], -1)
    return np.degrees(np.arccos(np.clip(up(Q) @ up(q0), -1, 1)))


# ======================================================================
# 一局
# ======================================================================
def first(cond, start=0):
    """第 start 步以后（不含）第一个成立的步，从 1 数。"""
    w = np.flatnonzero(cond[start:])
    return int(w[0]) + start + 1 if len(w) else None


class Run:
    def __init__(self, path, key, way, regions):
        with np.load(path) as z:
            self.d = {k: z[k] for k in z.files}
        self.m, self.way, self.key = json.loads(str(self.d["meta"])), way, key
        self.scene, self.say, self.judge, self.free, self.stop, self.slide = CELL[key]
        d = self.d
        self.P, self.Q, self.O, self.S = d["state_eef_pos"], d["state_eef_quat"], d["state_obj_pos"], d["state_site_pos"]
        q = d["state_gripper_qpos"]
        self.wide, self.T, self.cmd, self.g, self.who, self.stage = q[:, 0] - q[:, 1], len(d["action_cmd"]), d["action_cmd"], d["action_cmd"][:, 6], d["follow_who"], d["stage"].astype(int)
        self.mine, self.regions = self.who == 0, regions
        self.lines = [self.line(i) for i in range(len(self.say))]

    def at(self, name):
        """一样东西、一件设施的参考点每一行在哪。"""
        return self.O[:, ORDER.index(name)] if name in ORDER else self.S[:, SITE[name][0]]

    def line(self, n):
        """第 n 句：策略发的是哪几步，几个记号，报做完在第几步。"""
        word, on = self.say[n], self.mine & (self.stage == n)
        steps = np.flatnonzero(on) + 1
        x = {"word": word, "steps": steps, "shut": None, "open": None, "lift": None, "let": None, "near": None, "done": None}
        if not len(steps):
            return x
        x["shut"], x["open"] = first(on & (self.g > 0)), first(on & (self.g < 0))
        if word != "打开炉子":
            thing = self.at(ROW["放到炉子" if word == "拿起碗" else word][0])
            low = thing[steps[0] - 1, 2]
            carried = n > 0 and self.say[0] == "拿起碗"                # 拿稳了再说的新句，不算又拿起来一次
            x["lift"] = None if carried else first(on & (self.g > 0) & (thing[1:, 2] - low > 0.03) & (self.wide[1:] >= 0.002))
            x["let"] = None if x["lift"] is None else first(on & (self.g < 0), x["lift"])
            near = np.linalg.norm(self.P - thing, axis=1) < 0.150
            w = np.flatnonzero(near[steps[0] - 1:])
            x["near"] = int(w[0]) + steps[0] - 1 if len(w) else None
        if word != "拿起碗":                                        # 连着成立 10 步；中间停过，从 0 数
            c, was = 0, None
            for s in steps.tolist():
                c = (c + 1 if was == s - 1 or was is None else 1) if self.d["follow_pred"][s - 1, COL[word]] else 0
                was = s
                if c == 10:
                    x["done"] = s
                    break
        return x

    def firm(self, s):
        z = self.at(BOWL)[:, 2]
        return bool(self.wide[s] >= 0.002 and z[s] - z[0] > 0.015)

    # ---------------- 账 ----------------
    def ledger(self):
        """→ (补量 [哪一种, 还欠几毫米, 手碰没碰着, 净动几毫米], 照旧认了几次, 同一步里两样都有几次, 开头出界的)。只在开着的那支算。"""
        out, news, mends, learnt = [], 0, [], []
        B = w = S = np.zeros(2)
        L = over = shut = None
        chunk, prev, row, seen, door, aim, gone, low = -1, None, None, None, False, np.zeros(2), [False, False], 0.0
        paused_at, owe = None, {}
        far2 = lambda v: math.hypot(v[0], v[1])
        for s in range(1, self.T + 1):
            n, i, by = int(self.stage[s - 1]), s - 1, self.who[s - 1]
            word = self.say[n]
            word = "放到炉子" if word == "拿起碗" else word
            if by == 1:
                paused_at = i if paused_at is None else paused_at
            elif paused_at is not None:                             # 继续了：照策略做的那句还是原来那句，才看补不补
                if by == 0 and n == prev and row:
                    for which, V, ok in (("thing", self.at(row[0]), L is None and not shut and not gone[0]), ("goal", self.at(row[1]), L is not None and over is None and not gone[1])):
                        if ok and far2(V[i, :2] - seen) > 0.001 and far2(V[i, :2] - V[paused_at, :2]) > 0.001:
                            aim, seen = V[i, :2] - row[2 if which == "thing" else 3], V[i, :2]
                            mends.append([i, which, paused_at])
                paused_at = None
            if by == 0 and n != prev:                               # 这一句第一次叫策略：开账
                carried = n > 0 and self.say[n - 1 if self.stop != "swap" or n != 2 else 0] in ("拿起碗", "放到炉子") and word in ("放到炉子", "放到柜顶", "放到盘子") and self.say[0] == "拿起碗"
                prev, row, over, shut = n, None, None, None
                if word in ROW:
                    t, g, a, b = ROW[word]
                    row = (t, g, np.array(a) / 1000, np.array(b) / 1000)
                if not carried or row is None:
                    B = w = S = np.zeros(2)
                    L = None
                if row:
                    A, D = self.at(row[0]), self.at(row[1])
                    off = lambda p, old, high: far2(p[:2] - old) > 0.100 or abs(p[2] - high / 1000) > 0.020
                    gone = [gone[0] if carried else off(A[i], row[2], H[row[0]]), off(D[i], row[3], H[row[1]])]
                    out += [NAME[row[j]] for j in (0, 1) if gone[j] and not (j == 0 and carried)]
                    if carried:
                        L = i if L is None else L
                        aim, seen, door = np.zeros(2) if gone[1] else D[i, :2] - row[3], D[i, :2], np.linalg.norm(A[i] - D[i]) >= 0.100
                    else:
                        aim, seen, door, low = np.zeros(2) if gone[0] else A[i, :2] - row[2], A[i, :2], True, A[i, 2]
            a = np.zeros(2)
            if by == 0:
                owe[s] = 1000 * far2(aim - S)                       # 发这条命令以前还欠多少：这一步开头要补的已经补了，这一步还没有走
                chunk += self.d["follow_index"][i] == 0
                raw = self.d["follow_chunks"][chunk][self.d["follow_index"][i]].astype(np.float64)
                if row:
                    over = s if over is None and L is not None and raw[6] < 0 else over
                    lack = aim - B
                    if over is None and far2(lack) > 1e-9:
                        u = lack / 0.0135
                        u = u * min(1.0, 0.4 / far2(u))
                        a = np.clip(np.clip(raw[:2], -1, 1) + u, -1, 1) - np.clip(raw[:2], -1, 1)
                shut = s if shut is None and raw[6] > 0 else shut
            else:
                B, w = S, np.zeros(2)
            B, w = B + 0.0135 * a, 0.6 * w + 0.4 * 0.0135 * a
            S = S + w
            if row is None or n != prev:
                continue
            A, D, was = self.at(row[0]), self.at(row[1]), L
            if L is None and by == 0 and raw[6] > 0 and A[s, 2] - low > 0.03 and self.wide[s] >= 0.002:
                L, aim, seen, door = s, np.zeros(2) if gone[1] else D[s, :2] - row[3], D[s, :2], np.linalg.norm(A[s] - D[s]) >= 0.100
            elif L is None:
                last = shut is not None and self.last_grip(s) > 0
                door = door and not (last or np.linalg.norm(self.P[s] - A[s]) < 0.150)
                if door and not gone[0] and far2(A[s, :2] - seen) > 0.001:
                    aim, seen, news = A[s, :2] - row[2], A[s, :2], news + 1
                    learnt.append(s)
            if was is not None:
                door = door and not (over is not None or np.linalg.norm(A[s] - D[s]) < 0.100)
                if door and not gone[1] and far2(D[s, :2] - seen) > 0.001:
                    aim, seen, news = D[s, :2] - row[3], D[s, :2], news + 1
                    learnt.append(s)
        done = []
        for i, which, p in mends:
            x = self.lines[int(self.stage[i])]
            on = self.mine & (self.stage == self.stage[i])
            to = x["shut"] if which == "thing" else first(on & (self.g < 0), max(i, x["lift"] or 0))
            name = ROW["放到炉子" if x["word"] == "拿起碗" else x["word"]][0 if which == "thing" else 1]
            V = self.at(name)
            done.append([which, None if to is None else owe[to], any(b.startswith(NAMES_OF.get(name, name)) for b in self.touch(p + 1, i)), 1000 * far2(V[i, :2] - V[p, :2])])
        return done, news, sum(i + 1 in learnt for i, *_ in mends), out

    def last_grip(self, s):
        """到第 s 步为止，这一句里策略发的最近一条爪子命令。"""
        w = np.flatnonzero(self.mine[:s] & (self.stage[:s] == self.stage[s - 1]))
        return self.g[w[-1]] if len(w) else 0.0

    # ---------------- 碰着什么 ----------------
    def touch(self, a, b):
        """第 a～b 步，手臂和爪子碰着的刚体名。"""
        B, S, C = self.d["follow_cap_bodies"].tolist(), self.d["follow_cap_contact_step"], self.d["follow_cap_contact_body"]
        robot, out = [x.split("_")[0] in ("robot0", "gripper0", "mount0") for x in B], set()
        for i, j in C[(S >= a - 1) & (S <= b - 1)].tolist():
            if robot[i] != robot[j]:
                out.add(B[j] if robot[i] else B[i])
        return out

    # ---------------- 数成一行 ----------------
    def row(self):
        L, T, d = self.lines, self.T, self.d
        pred, n = d["follow_pred"], int(self.stage[-1])
        judged = [self.say[j] for j in self.judge]
        dones = [L[j]["done"] is not None for j in self.judge]
        won = all(dones)
        f = L[0]["lift_f"] = None
        if self.say[0] == "拿起碗":
            z = self.at(BOWL)[:, 2]
            up = first(self.mine & (self.stage == 0) & (self.g > 0) & (z[1:] - z[0] > 0.03))
            f = up if up is not None and up + 10 <= T and all(self.firm(s) for s in range(up + 1, up + 11)) else None
        p = first(self.who == 1)
        p = None if p is None else p - 1
        last, x = int(self.who[-1]), L[n]
        kind, stuck = None, last == 6 and int(d["lift"][-1]) == 20 and self.P[T, 2] - self.P[T - 20, 2] < 0.05
        limit = 300 if x["word"] == "拿起碗" or x["word"] not in ("放到炉子", "放到柜顶", "放到盘子") else 240
        refused = last == 4 and f is not None and T == f + WAIT and any(self.firm(s) for s in range(T - 9, T + 1)) or last == 1 and T == p + HOLD + 1 and self.stop == "swap"
        if not won:
            if refused:
                kind = "被拒"
            elif last in (1, 4):
                kind = "没拿稳"
            elif stuck:
                kind = "没退开"
            elif last == 0 and len(x["steps"]) == limit:
                carried = n > 0 and self.say[0] == "拿起碗"
                kind = "没拿起来" if x["word"] == "拿起碗" or not carried and x["word"] in ROW and x["lift"] is None else "放超时"
            else:
                kind = "步数满" if T == CAP else "别的"
        issued = []
        for j, word in enumerate(self.say):
            yes = j == 0 or bool((self.stage >= j).any())
            if self.say[0] == "拿起碗" and j == 1:
                yes = yes or refused and last == 4
            if self.stop == "swap" and j == 2:
                yes = yes or p is not None and T > p + HOLD
            issued.append([word, yes, f is not None if word == "拿起碗" else L[j]["done"] is not None])
        end = L[-1]["done"]
        over = np.zeros(T + 1, bool)
        for i, o in enumerate(ORDER):
            if o not in self.free:
                over |= (1000 * np.linalg.norm(self.O[:, i] - self.O[0, i], axis=1) >= 20) | (lean(d["state_obj_quat"][0, i], d["state_obj_quat"][:, i]) >= 30)
        pieces, why, robot, other = self.slid(f, p)
        mark = {"far": (0, "shut"), "near": (0, "shut"), "held": (0, "let"), "swap": (1, "open")}.get(self.stop)
        before = None if p is None else (lambda s: s is not None and s <= p)(L[mark[0]][mark[1]])
        mends, news, both, out = self.ledger() if self.way == "on" else ([], 0, 0, [])
        names, whole = self.touch(1, T), end is not None and T == end + TAIL
        things = [b[:-5] if b.endswith("_main") else b for b in names]
        hit = [w for w, head in (("柜子", "wooden_cabinet_1_"), ("酒架", "wine_rack_1_"), ("炉子", "flat_stove_1_")) if any(b.startswith(head) for b in names)] + ["别的东西"] * any(b in ORDER and b not in self.free for b in things)
        halted = None if not self.stop else "按了" if p is not None else "一直没近" if self.stop == "near" and L[0]["near"] is None else "没拿起来" if self.stop == "held" and L[0]["lift"] is None else "早早做完了" if any(v["done"] for v in L) else "没走到"
        return [won, all(bool(pred[:, COL[w]].any()) for w in judged), all(bool(pred[-1, COL[w]]) for w in judged), kind, issued[1][1] if len(self.judge) == 2 else None, issued, whole, stuck, T, bool(over[-1]), bool(over.any()), pieces, why, robot, other, self.drift(), f, p, halted, before, mends, news, both, out, self.moves(), hit]

    def slid(self, f, p):
        n, z, hits = int(self.d["follow_slide"].sum()), self.slide, self.m["slid"]["hits"]
        if z is None or z[0] == "start":
            return n, "不滑" if z is None else "开局就摆好了", None, None
        robot, other = any("robot0_base" in h for h in hits), any(set(h) - {"robot0_base"} for h in hits)
        lift = self.lines[0]["lift"]
        if n == 10:
            why = "滑满了"
        elif {"wait": f, "stop": p, "lift": lift}[z[0]] is None:
            why = {"wait": "没拿稳", "stop": "没停成", "lift": "没拿起来"}[z[0]]
        else:
            mark = z[2] and self.lines[z[2][0]][z[2][1]]
            why = "回合结束了" if mark is None else "合过爪了" if z[2][1] == "shut" else "张过爪了"
        return n, why, robot, other

    def drift(self):
        """两次平移之间，那样东西自己走掉的，最多几毫米。仿真状态里：时间、9 个关节，再依次是四样东西各 7 个数。"""
        a, b = self.d["follow_slide_before"], self.d["follow_slide_after"]
        if not len(a):
            return None
        i = 10 + 7 * ORDER.index(self.slide[1])
        return max([0.0, *(1000 * float(np.linalg.norm(x - y)) for x, y in zip(a[1:, i:i + 3], b[:-1, i:i + 3]))])

    def moves(self):
        """每次移位：[去做哪句, 几步, 完了离起始区域几毫米]；没走完的不算。"""
        out, s = [], 1
        while s <= self.T:
            if self.who[s - 1] != 3:
                s += 1
                continue
            a, n = s, int(self.stage[s - 1])
            while s <= self.T and self.who[s - 1] == 3:
                s += 1
            if s <= self.T:                                         # 后面还有别的步：走完了
                word = self.say[n]
                out.append([word, s - a, 1000 * float(np.linalg.norm(self.P[s - 1] - np.array(self.regions[TEXT["放到炉子" if word == "拿起碗" else word]]["pos_mean"])))])
        return out

    # ---------------- 停住、移位的命令 ----------------
    def worst(self):
        """不是策略发的每一步，照公式另算，最多差多少。"""
        far, s = 0.0, 1
        while s <= self.T:
            w = self.who[s - 1]
            if w == 0:
                s += 1
                continue
            a = s - 1                                               # 这一段从第几行的位姿起
            r = self.regions[TEXT[self.say[int(self.stage[a])]]] if w == 3 and self.say[int(self.stage[a])] != "拿起碗" else None
            while s <= self.T and self.who[s - 1] == w:
                i = s - 1
                p0, q0, g = self.P[a], self.Q[a], {1: 0.0, 4: 1.0}.get(int(w), -1.0)
                if w == 6:
                    p0 = p0 + np.array([0, 0, 0.06])
                if w == 3:
                    t, ph = np.array(r["pos_mean"]), int(self.d["phase"][i])
                    top = max(self.P[a][2], t[2])
                    p0, q0 = (np.r_[p0[:2], top], np.r_[t[:2], top], t, t)[ph], r["quat_mean_xyzw"] if ph == 3 else q0
                far = max(far, float(np.abs(pull(p0, q0, g, self.P[i], self.Q[i]) - self.cmd[i]).max()))
                s += 1
        return far


NAMES_OF = {"炉": "flat_stove_1", "柜": "wooden_cabinet_1"}


def one(job):
    base, batch, cell, e, regions = job
    out = {}
    for way in ("off", "on"):
        r = Run(Path(base) / batch / f"steps/{cell}_{way}_ep{e:03d}.npz", (batch, cell), way, regions)
        out[way] = r.row(), r.worst()
    return batch, cell, e, out


# ======================================================================
# 数
# ======================================================================
KEY = {k: i for i, k in enumerate(("won", "ever", "last", "kind", "begun", "said", "whole", "stuck", "steps", "bump", "tipped", "pieces", "why", "robot", "other", "drift", "f", "pressed", "halted", "before", "mends", "news", "both", "out", "moves", "touch"))}
half = lambda v: float(np.median(v)) if len(v) else None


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
        a, b = np.array(up)[idx].sum(1).tolist(), np.array(many)[idx].sum(1).tolist()
        mine = [Fraction(x, y) for x, y in zip(a, b)]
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


def contrast(D, cells, key, pick, starts):
    G = {" ".join(c): (CELL[c][0], [(e % starts, int(on[KEY[key]]), int(off[KEY[key]])) for e, on, off in D[c]]) for c in cells}
    each = {}
    for c, (k, g) in G.items():
        d, won, lost = [(s, a - b) for s, a, b in g], sum(a > b for _, a, b in g), sum(a < b for _, a, b in g)
        diff, lo, hi = interval([(k, d)], pick, starts)
        each[c] = {"n": len(g), "on": sum(a for _, a, _ in g), "off": sum(b for *_, b in g), "lost": lost, "won": won, "diff": diff, "lo": lo, "hi": hi, "empty": 0, "p": mcnemar(won, lost), "flip": flip(d)}
    diff, lo, hi = interval([(k, [(s, a - b) for s, a, b in g]) for k, g in G.values()], pick, starts)
    return {**{y: sum(v[y] for v in each.values()) for y in ("n", "on", "off", "lost", "won")}, "diff": diff, "lo": lo, "hi": hi, "empty": 0, "each": each}


FAILS = ("没拿起来", "没拿稳", "放超时", "没退开", "被拒", "步数满", "别的")
REASONS = ("滑满了", "没拿稳", "没停成", "没拿起来", "合过爪了", "张过爪了", "回合结束了")


def table(D):
    out = {}
    for c in ALL:
        rows, y = D[c], {}
        for w, i in (("off", 2), ("on", 1)):
            A = [r[i] for r in rows]
            col = lambda k, A=A: [a[KEY[k]] for a in A]
            v = {"n": len(A), **{f"停在 {k}": col("kind").count(k) for k in FAILS}, "后一句没启动": sum(x is False for x in col("begun")), "整串走完": sum(col("whole")), "步数": half(col("steps")), "碰倒 末帧": sum(col("bump")), "碰倒 途中": sum(col("tipped")), "没退开": sum(col("stuck"))}
            for j, word in enumerate(CELL[c][1]):
                v[f"第 {j + 1} 句 {word} 说了"], v[f"第 {j + 1} 句 {word} 成了"] = sum(a[KEY["said"]][j][1] for a in A), sum(a[KEY["said"]][j][2] for a in A)
            if c[0] == "moved":
                v |= {f"滑 {k}": col("why").count(k) for k in REASONS} | {"滑 段数": sum(col("pieces")), "滑 碰着机器人": sum(bool(x) for x in col("robot")), "滑 碰着别的": sum(bool(x) for x in col("other")), "滑 自己走掉最多": max((x for x in col("drift") if x is not None), default=None)}
            v |= {f"按停 {k}": col("halted").count(k) for k in ("按了", "一直没近", "没拿起来", "早早做完了", "没走到")} | {"停以前就合了、张了": sum(bool(x) for x in col("before"))}
            v |= {f"碰着 {k}": sum(k in x for x in col("touch")) for k in ("柜子", "酒架", "炉子", "别的东西")}
            moves = [m for x in col("moves") for m in x]
            v |= {"移位 次": len(moves), "移位 步": half([m[1] for m in moves]), "移位 完了离多远": half([m[2] for m in moves]), "移位 完了最远": max((m[2] for m in moves), default=None)}
            if w == "on":
                M, news = [m for x in col("mends") for m in x], col("news")
                v |= {"补 局": sum(bool(x) for x in col("mends")), "补 次": len(M), "补 还欠": half([m[1] for m in M if m[1] is not None]), "补 没等到合张": sum(m[1] is None for m in M), "照旧认 次": sum(news), "照旧认 局": sum(x > 0 for x in news), "两样都有 局": sum(a > 0 and bool(b) for a, b in zip(news, col("mends")))}
                v |= {f"出界 {k}": sum(k in x for x in col("out")) for k in NAME.values()}
            y[w] = v
        if c[0] == "moved":
            both = [(on[KEY["pieces"]] == 10, off[KEY["pieces"]] == 10) for _, on, off in rows]
            y["两支"] = {"都滑满": both.count((True, True)), "只有开滑满": both.count((True, False)), "只有关滑满": both.count((False, True)), "都没滑满": both.count((False, False)), "两支停以前都没合没张": sum(on[KEY["before"]] is False and off[KEY["before"]] is False for _, on, off in rows)}
            full = [r for r, b in zip(rows, both) if b == (True, True)]
            y["都滑满的"] = {"n": len(full), "on": sum(r[1][0] for r in full), "off": sum(r[2][0] for r in full)}
        out[" ".join(c)] = y
    return out


def bets(T, ok, five):
    """双方预测逐条 → {名字: 对不对}。"""
    out, near = {}, {c: Fraction(100 * v["on"], v["n"]) for c, v in T["六"]["each"].items()}
    mine, rest = near["moved near_2"], [v for c, v in near.items() if c != "moved near_2"]
    B = {"Claude": ((1, "0.5", "6"), (1, "45", "65"), (1, "40", "60"), (1, "45", "68"), (1, "-1", "1.5"), (1, "14", "36")), "Astra": ((1, "0", "5"), (1, "42", "62"), (1, "32", "55"), (1, "38", "60"), (1, "-0.8", "1.2"), (0, "2", "16"))}
    for who, v in B.items():
        for n, ((want, a, b), i) in enumerate(zip(v, "一二三四五六"), 1):
            passed = ok[i] if i in ok else ok[f"{i}甲"] and ok[f"{i}乙"]
            diff = five[i]["diff"] if i in five else T[i]["diff"]
            out[f"预测 {who} {n}"] = passed == bool(want) and Fraction(a) <= diff <= Fraction(b)
    out["预测 Claude 7"], out["预测 Astra 7"] = mine < 40 and mine <= min(rest), mine < 45 and mine < min(rest)
    return out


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
    ap.add_argument("--calm", type=int, default=200)
    ap.add_argument("--moved", type=int, default=100)
    ap.add_argument("--starts", type=int, default=50)
    ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()
    regions = json.loads(Path(a.regions).read_text())["instructions"]
    jobs = [(a.base, b, c, e, regions) for b, c in ALL for e in range(a.calm if b == "calm" else a.moved)]
    with Pool(a.jobs) as pool:
        got = pool.map(one, jobs, chunksize=8)
    D, arms, worst = {c: [] for c in ALL}, {}, 0.0
    for b, c, e, out in got:
        D[b, c].append((e, out["on"][0], out["off"][0]))
        for w in ("off", "on"):
            arms[f"{b} {c} {w} {e}"] = out[w][0]
            worst = max(worst, out[w][1])
    pick = np.random.default_rng(20271102).integers(0, a.starts, (a.draws, 4, a.starts))
    T = {i: contrast(D, g, "bump" if i == "五" else "won", pick, a.starts) for i, g in GROUP.items()}
    line = {"一": -5, "五": 2}
    ok = {i: bool(v["hi"] < 2 if i == "五" else v["lo"] > line.get(i, 10)) for i, v in T.items()}
    sums = lambda c, k: (sum(on[KEY[k]] for _, on, _ in D[c]), sum(off[KEY[k]] for *_, off in D[c]))
    three = {" ".join(c): {k: {"on": x, "off": y, "diff": Fraction(100 * (x - y), len(D[c]))} for k in ("won", "ever", "last") for x, y in [sums(c, k)]} for c in ALL}
    groups = {i: {k: {y: v[y] for y in ("diff", "lo", "hi")} for k in ("ever", "last") for v in [contrast(D, g, k, pick, a.starts)]} for i, g in GROUP.items() if i != "五"}
    five = {i: {y: v[y] for y in ("n", "on", "off", "diff", "lo", "hi")} for i in "二四" for v in [contrast(D, GROUP[f"{i}甲"] + GROUP[f"{i}乙"], "won", pick, a.starts)]}
    flat = {}

    def put(head, v):
        for k, x in v.items():
            put(f"{head} {k}", x) if isinstance(x, dict) else flat.__setitem__(f"{head} {k}", x)
    put("R", {"tests": T, "ok": ok, "three": three, "three groups": groups, "five": five, "cells": table(D)})
    flat["R halt"] = sorted(" ".join(c) for c in GROUP["一"] if three[" ".join(c)]["won"]["diff"] <= -8)
    flat["R stray"] = [[" ".join(c), e, m[0], m[2], m[3]] for c in ALL[:9] for e, on, _ in D[c] for m in on[KEY["mends"]]]
    print(json.dumps(plain({"数": flat | bets(T, ok, five), "支": arms, "命令差": worst}), ensure_ascii=False))


if __name__ == "__main__":
    main()
