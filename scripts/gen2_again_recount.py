"""半路又挪（P）：另写的一份重算（docs/gen2/again.md 第 6 节第 9 条和登记）。只用 numpy 和标准库，不导入 cerebel：从 P、N、J 原始的逐步记录重算报表里的每一个数，和报表用的程序各写各的。

    python scripts/gen2_again_recount.py runs/gen2_again      # 打印一个 JSON：{数: {名字: 数}, 支: {…逐局逐支，旧记录也在里面}}；gen2_again.py verify 会叫它，并逐个比
事件、账、门、认都自己数：从策略原来的命令、真的状态一步一步重算，不看记录里写的 B、S、第几步换、门、滑了几段；一段滑多少照公式和 N 那一局试了几个方向另算；做没做成、碰没碰着都看逐步的。
区间：每次重抽、每一格的分子分母都是整数，通分以后全是整数，排序、插值、判过不过线都不用浮点数。分数写成 [分子, 分母]。
"""
import argparse
import json
import math
from fractions import Fraction as F
from multiprocessing import Pool
from pathlib import Path

import numpy as np

NAMES = ["akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"]      # state_obj_pos 和仿真状态的次序，读的时候核
COOK, SHELF = "flat_stove_1_cook_region", "wooden_cabinet_1_top_side"
JOB = {1: (0, ("site", COOK), (-89.64, -0.62), (-260.24, 210.23)), 2: (2, ("site", SHELF), (-200.37, -49.06), (25.98, -255.14)), 7: (1, ("obj", 0), (-49.70, 130.59), (-85.62, 1.56)), 9: (0, ("obj", 3), (-90.76, -0.09), (48.57, -19.22))}      # 要抓第几样，目的地，两个老地方（毫米）
WHO = (1, 2, 7, 9)
CELLS = (("thing", 1), ("thing", 2), ("thing", 7), ("goal", 7), ("goal", 9))
WHEN, LEVELS = {"thing": (10, 15, 20), "goal": (0, 5, 10)}, ("主要的", "晚一点", "更晚")
TAG, PLACE, WAY = {"thing": "grab", "goal": "carry"}, {"thing": "去抓", "goal": "拿着走"}, {"again": "更新", "walk": "冻结"}
START, HERE = "一开始就挪好的 N", "N 原位"
FIVE = ("摆不成", "没合过爪", "合了没拿起来", "拿起来没张过爪", "拿起来又张过爪")
KINDS = ("没拿起来", "中途掉了", "放偏了", "别的")
BIG = (("wooden_cabinet_1_", "柜子"), ("wine_rack_1_", "酒架"), ("flat_stove_1_", "炉子"))
ARMS = ("柜子", "酒架", "炉子", "别的东西")
HELD = {1: (*ARMS, "桌子"), 9: (*ARMS, "目的地", "桌子"), 7: ("目的地",), 2: ("别的东西",)}
STOPS = ("滑满了", "合过爪了", "张过爪了", "一直没拿起来", "回合结束了")
SHUTS = ("合过爪", "近了", "张爪", "一拿起来就近")
LINES = {"一": ("lo", 10), "二": ("lo", 10), "三": ("lo", -5), "四": ("lo", -5), "五": ("hi", 2)}
BASIC = ("success", "at", "close", "lift", "leave", "five", "kind", "fell", "bump", "ever", "pushed", "one", "two", "held", "empty", "run one", "run two", "line", "stall")
MINE = ("changed", "over", "event", "lag", "arrive", "pieces", "first", "why", "door", "through", "news", "robot", "other", "drift")
cell = lambda a, k: f"{a} #{k}"
arm_name = lambda a, t, w: f"{a}{t:02d}_{w}"
DOORS = [0.150, 0.100]                                              # 去抓、拿着走的门（米）；假批次会给别的


def load(path):
    with np.load(path) as z:
        m = json.loads(str(z["meta"]))
        if m.get("nowhere"):
            return m, None
        if m["state_objects"] != NAMES:
            raise ValueError("次序变了")
        want = ("action_cmd", "held", "own", "state_eef_pos", "state_obj_pos", "state_obj_quat", "state_site_pos", "state_gripper_qpos", "contact_bodies", "contact_mask", "cap_bodies", "cap_contact_step", "cap_contact_body")
        return m, {c: z[c] for c in want} | {c: z[c] for c in ("walk_raw", "slide_before", "slide_after") if c in z.files}


def kind_of(body, thing, goal):
    """刚体名 → 哪一样。"""
    for head, word in BIG:
        if body.startswith(head):
            return word
    if body == "table":
        return "桌子"
    if body.endswith("_main") and body[:-5] in NAMES:
        i = NAMES.index(body[:-5])
        return "" if i == thing else "目的地" if i == goal else "别的东西"
    return ""


def stuck(m, r, own):
    """沿命令方向进展小，第一次报在第几步；stalled 第一次报在第几步。"""
    c, P, stop, T = r["action_cmd"].tolist(), (r["state_eef_pos"] * 1000).tolist(), (r["held"] > 0).tolist(), len(r["held"])
    shut = next((s for s in range(1, T + 1) if c[s - 1][6] > 0), None)
    end = next((s for s in range(shut, T + 1) if c[s - 1][6] < 0), T + 1) if shut else T + 1
    row, line = 0, None
    push = [[min(1.0, max(-1.0, v)) for v in x[:3]] for x in c]
    for s in range(10, end):                                        # 第 s 步做完，往回看 10 步
        good = not any(stop[s - 10: s])
        if good:
            v = [12 * math.fsum(x[i] for x in push[s - 10: s]) for i in range(3)]
            far = math.sqrt(sum(x * x for x in v))
            good = far >= 15 - 1e-12 and sum((P[s][i] - P[s - 10][i]) * v[i] for i in range(3)) / far < 0.2 * far
        row = row + 1 if good else 0
        if row == 20:
            line = s
            break
    first = own[0] + 1 if own else None
    stall = next((y["step"] for y in m["events"] if y["kind"] == "stalled" and y["step"] < end and (first is None or y["step"] <= first)), None)
    return None if line and first and first < line else line, stall


def longest(hits, a, b):
    """第 a 步以后、第 b 步以前，每一类连着碰最久的一段 [几步, 从, 到]。"""
    out = {}
    for w in ARMS:
        steps = sorted({s for s, x in hits if x == w and a < s < b})
        runs, i = [], 0
        while i < len(steps):
            j = i
            while j + 1 < len(steps) and steps[j + 1] == steps[j] + 1:
                j += 1
            runs.append([j - i + 1, steps[i], steps[j]])
            i = j + 1
        if runs:
            out[w] = max(runs, key=lambda v: (v[0], -v[1]))
    return out


def book(r, X, Y, H, old, follow):
    """账、换、门、认：一步一步重算，只用普通的数。X、Y、H：要抓的、目的地、手每一行的位置（三个数）。"""
    raw, grip, wide = r["walk_raw"].astype(float).tolist(), r["action_cmd"][:, 6].tolist(), (r["state_gripper_qpos"][:, 0] - r["state_gripper_qpos"][:, 1]).tolist()
    unit, T = 0.27 * 0.05, len(raw)
    away = lambda p, q: [p[i] - q[i] / 1000 for i in (0, 1)]
    aim, known, door, news, shut = away(X[0], old[0]), X[0][:2], True, [], []
    B, w, S, change, stop, path = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], None, None, [[0.0, 0.0]]
    for s in range(1, T + 1):
        x = raw[s - 1]
        if change and not stop and x[6] < 0:
            stop = s
        owe, add = [aim[i] - B[i] for i in (0, 1)], [0.0, 0.0]
        if not stop and math.hypot(*owe) > 1e-9:
            u = [v / unit for v in owe]
            size = math.hypot(*u)
            u = [v * min(1.0, 0.4 / size) for v in u]
            base = [min(1.0, max(-1.0, x[i])) for i in (0, 1)]
            add = [min(1.0, max(-1.0, base[i] + u[i])) - base[i] for i in (0, 1)]
        B = [B[i] + unit * add[i] for i in (0, 1)]
        w = [0.6 * w[i] + 0.4 * (unit * add[i]) for i in (0, 1)]
        S = [S[i] + w[i] for i in (0, 1)]
        path.append(S)
        new = not change and grip[s - 1] > 0 and X[s][2] - X[0][2] > 0.03 and wide[s] >= 0.002
        if new:
            change, aim = s, away(Y[s], old[1])
        if not follow:
            continue
        near = math.dist(X[s], Y[s]) < DOORS[1] if change else math.dist(H[s], X[s]) < DOORS[0]
        if new:
            door, known = not near, Y[s][:2]
            if near:
                shut.append(("goal", s, SHUTS[3]))
            continue
        reason = (SHUTS[2] if stop else SHUTS[1] if near else None) if change else SHUTS[0] if grip[s - 1] > 0 else SHUTS[1] if near else None
        if door and reason:
            door = False
            shut.append(("goal" if change else "thing", s, reason))
        spot = (Y if change else X)[s]
        if door and math.dist(spot[:2], known) > 0.001:
            known, aim = spot[:2], away(spot, old[1 if change else 0])
            news.append(["goal" if change else "thing", s, list(aim)])
    return {"changed": change, "over": stop, "S": path, "news": news, "shut": shut}


def one(job):
    """一支。job：(路径, 指令, 滑哪样、第几步以后, 是不是更新, N 那一局的路径, 编号)。"""
    path, k, slide, follow, other, e = job
    m, r = load(path)
    if r is None:
        return None
    g, (sort, where), *old = JOB[k]
    goal = where if sort == "obj" else None
    H, O, Q, c, T = r["state_eef_pos"], r["state_obj_pos"], r["state_obj_quat"], r["action_cmd"][:, 6].tolist(), len(r["held"])
    X, Y = O[:, g].tolist(), (O[:, where] if sort == "obj" else r["state_site_pos"][:, m["state_sites"].index(where)]).tolist()
    high = [p[2] - X[0][2] for p in X]
    shut = next((s for s in range(1, T + 1) if c[s - 1] > 0), None)
    up = next((s for s in range(1, T + 1) if c[s - 1] > 0 and high[s] > 0.03), None)
    let = up and next((s for s in range(up + 1, T + 1) if c[s - 1] < 0), None)
    own = [i for i, v in enumerate(r["own"].tolist()) if v == 1]
    line, stall = stuck(m, r, own)
    apart = O[:, g] - H
    fell = bool(up) and any(math.dist(apart[s], apart[up]) > 0.08 for s in range(up + 1, let or T + 1))
    # 碰倒别的
    over = np.zeros(T + 1, bool)
    for i in [i for i in range(4) if i not in (g, goal)]:
        (x0, y0, z0, w0), q = Q[0, i], Q[:, i]
        dx = q[:, 3] * -x0 + q[:, 0] * w0 + q[:, 1] * -z0 - q[:, 2] * -y0      # 后来的朝向 × 起始朝向的逆：绕水平轴转了多少
        dy = q[:, 3] * -y0 + q[:, 1] * w0 + q[:, 2] * -x0 - q[:, 0] * -z0
        over |= (np.sqrt(((O[:, i] - O[0, i]) ** 2).sum(1)) * 1000 >= 20) | (np.degrees(2 * np.arcsin(np.clip(np.hypot(dx, dy), 0, 1))) >= 30)
    # 接触
    body, robot = [str(b) for b in r["cap_bodies"]], ("robot0", "gripper0")
    hits = {(int(s) + 1, kind_of(body[j] if body[i].startswith(robot) else body[i], g, goal)) for s, (i, j) in zip(r["cap_contact_step"], r["cap_contact_body"].tolist()) if body[i].startswith(robot) != body[j].startswith(robot)}
    met = lambda a, b: [w for w in ARMS if any(a < s < b and x == w for s, x in hits)]
    two = held = None
    if up:
        end, held = let or T + 1, []
        two = met(up, end)
        for n, name in enumerate(str(b) for b in r["contact_bodies"]):
            if r["contact_mask"][up: end - 1, n].any() and not name.startswith(robot):
                held.append(kind_of(name, g, goal) if g == 0 else ("目的地" if goal == 0 else "别的东西") if name == f"{NAMES[g]}_main" else "")
        held = [w for w in HELD[k] if w in held]
    won = bool(own)
    out = {"success": won, "at": own[0] + 1 if own else None, "close": shut, "lift": up, "leave": let, "five": FIVE[4 if let else 3 if up else 2 if shut else 1], "kind": None if won else KINDS[0 if not up else 1 if fell else 2 if let else 3], "fell": fell, "bump": bool(over[-1]), "ever": bool(over.any()), "pushed": None if goal is None else 1000 * math.dist(O[-1, goal], O[0, goal]),
           "one": met(0, shut or T + 1), "two": two, "held": held, "empty": bool(up and let == up + 1), "run one": longest(hits, 0, shut or T + 1), "run two": longest(hits, up, let or T + 1) if up else None, "line": line, "stall": stall}
    more = {"start": O[0, g].tolist()}
    if "walk_raw" in r and (slide or follow):
        b = book(r, X, Y, H.tolist(), old, follow)
        more["news"] = b["news"]
    if slide:
        a, t = slide
        tries = len(load(other)[0]["placed"]["tries"])
        th = 2 * math.pi * TURN[k, e, int(a == "goal"), tries - 1]
        piece = [0.05 * math.cos(th) / 10, 0.05 * math.sin(th) / 10]
        base = t if a == "thing" else None if b["changed"] is None else b["changed"] + t
        halt = shut if a == "thing" else next((s for s in range(b["changed"] + 1, T + 1) if c[s - 1] < 0), None) if b["changed"] else None
        at = [] if base is None else [s for s in range(base + 1, base + 11) if s <= min(T, halt or T)]
        why = STOPS[3] if base is None else STOPS[0] if len(at) == 10 else STOPS[1 if a == "thing" else 2] if halt else STOPS[4]
        P, place = X if a == "thing" else Y, old[a == "goal"]
        gap = lambda s: math.dist([P[s][i] - place[i] / 1000 for i in (0, 1)], b["S"][s])
        event = shut if a == "thing" else b["over"]
        got = next((s for s in range(at[-1], event or T + 1) if gap(s) < 0.001), None) if at else None
        door = next(([s, w] for x, s, w in b["shut"] if x == a), None)
        col = 10 + 7 * (g if a == "thing" else goal)
        B, A = r["slide_before"][:, col: col + 3].tolist(), r["slide_after"][:, col: col + 3].tolist()
        touch = m["slid"]["hits"]
        if a == "goal" and at:
            out["pushed"] = 1000 * math.sqrt(sum((O[-1, goal, i] - O[0, goal, i] - (len(at) * piece[i] if i < 2 else 0)) ** 2 for i in range(3)))
        out |= {"changed": b["changed"], "over": b["over"], "event": event, "lag": 1000 * gap(event - 1) if event else None, "arrive": got - at[0] + 1 if got is not None else None, "pieces": len(at), "first": at[0] if at else None, "why": why, "door": door, "through": sum(s <= door[0] for s in at) if door else None, "news": len(b["news"]),
                "robot": any("robot0_base" in h for h in touch), "other": any([x for x in h if x != "robot0_base"] for h in touch), "drift": max([1000 * math.dist(q, p) for p, q in zip(A, B[1:])], default=0.0) if at else None}
        more["end"] = A[-1] if A else None
    return out, more


def brief(job):
    """旧记录只要三样：做没做成，进展小、stalled 报在第几步。"""
    m, r = load(job)
    if r is None:
        return None
    own = [i for i, v in enumerate(r["own"].tolist()) if v == 1]
    return [bool(own), *stuck(m, r, own)]


TURN = np.random.default_rng(20270401).random((11, 400, 2, 10))      # 挪的方向，登记的公式


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--n-root", default="runs/gen2_walk")
    ap.add_argument("--j", default="runs/gen2_align")
    for n, v in (("starts", 50), ("draws", 10_000), ("n", 400), ("few", 200), ("still", 100)):
        ap.add_argument(f"--{n}", type=int, default=v)
    ap.add_argument("--doors", type=float, nargs=2, default=None)
    z = ap.parse_args()
    if not Path(z.root).is_dir():
        raise SystemExit(f"没有 {z.root}")
    if z.doors:
        DOORS[:] = z.doors
    S, D, N, FEW, out = z.starts, z.draws, z.n, z.few, {}
    n_of = lambda a, k, e: f"{z.n_root}/walk/steps/{a}_walk_i{k:02d}_ep{e:03d}.npz"
    j_of = lambda a, k, e: f"{z.n_root}/align/steps/{a}_align_i{k:02d}_ep{e:03d}.npz" if a != "here" and e >= FEW else f"{z.j}/{'here' if a == 'here' else 'moved'}/steps/{a}_align_i{k:02d}_ep{e:03d}.npz"
    places = [("here", k) for k in WHO] + list(CELLS)
    with Pool(12) as pool:
        ids = [(a, k, e) for a, k in places for e in range(N)]
        A = dict(zip([("here" if a == "here" else f"start_{a}", k, e) for a, k, e in ids], pool.map(one, [(n_of(a, k, e), k, None, False, None, e) for a, k, e in ids], 8)))
        old = {(w, a, k, e): v for w, f in (("N", n_of), ("J", j_of)) for (a, k, e), v in zip(ids, pool.map(brief, [f(*i) for i in ids], 8))}
        jobs = {}
        for a, k in CELLS:
            for i, t in enumerate(WHEN[a]):
                for w in ("again", "walk"):
                    for e in range(N if (i, w) == (0, "again") else FEW):
                        jobs[arm_name(a, t, w), k, e] = None if A[f"start_{a}", k, e] is None else (f"{z.root}/{'late' if i else 'main'}/steps/{TAG[a]}{t:02d}_{w}_i{k:02d}_ep{e:03d}.npz", k, (a, t), w == "again", n_of(a, k, e), e)
        real = [i for i, v in jobs.items() if v]
        A |= dict.fromkeys(jobs) | dict(zip(real, pool.map(one, [jobs[i] for i in real], 8)))
        calm = [(k, e) for k in WHO for e in range(z.still)]
        quiet = dict(zip(calm, pool.map(one, [(f"{z.root}/still/steps/here_again_i{k:02d}_ep{e:03d}.npz", k, None, True, None, e) for k, e in calm], 8)))
    pick = np.random.default_rng(20270703).integers(0, S, (D, 4, S))
    many = np.stack([(pick == s).sum(2) for s in range(S)], 2)      # 每次重抽、每条指令，每个起点抽到几次
    has = lambda w, k, e: A.get((w, k, e)) is not None              # 有这一支，而且摆得成
    arm = lambda w, k, e: A[w, k, e][0]
    all_of = lambda w, k, n=None: [arm(w, k, e) for e in range(min(N, n or N)) if has(w, k, e)]
    half = lambda v: float(np.median(v)) if len(v) else None
    nine = lambda v: float(np.quantile(v, 0.9)) if len(v) else None

    def put(head, **kw):
        out.update({f"{head} {n}": v for n, v in kw.items()})

    # ================================================================ 区间
    def cut(v, p):
        """排好序的整数，第 p × (个数 − 1) 个，线性插值。"""
        at = p * (len(v) - 1)
        i = at.numerator // at.denominator
        return v[i] + (at - i) * (v[min(i + 1, len(v) - 1)] - v[i])

    def spread(cells):
        """[(指令, [(起点, 差)])] → (差, 下, 上, 有的格一对都没抽到的几次)，百分点，精确分数。"""
        if any(not g for _, g in cells):
            return None, None, None, 0
        tops, lows = [], []
        for k, g in cells:
            a, b = np.zeros(S, np.int64), np.zeros(S, np.int64)
            for s, d in g:
                a[s] += d
                b[s] += 1
            w = many[:, WHO.index(k)]
            tops.append((w @ a).tolist())
            lows.append((w @ b).tolist())
        diff = sum(F(sum(d for _, d in g), len(g)) for _, g in cells) * 100 / len(cells)
        empty = sum(any(v[i] == 0 for v in lows) for i in range(D))
        if empty:
            return diff, None, None, empty
        base = math.lcm(*{n for v in lows for n in v})              # 通分：每一格的分母都整除它
        rows = sorted(sum(t[i] * (base // n[i]) for t, n in zip(tops, lows)) for i in range(D))
        return diff, *(F(cut(rows, p)) * 100 / (base * len(cells)) for p in (F(1, 40), F(39, 40))), 0

    def sign(g):
        """按起点整簇翻符号：总和落在每个数上的有几种，摊在一条线上数。"""
        by = [0] * S
        for s, d in g:
            by[s] += d
        size, live = sum(map(abs, by)), [d for d in by if d]
        ways = [0] * (2 * size + 1)
        ways[size] = 1
        for d in live:
            ways = [(ways[i - d] if 0 <= i - d <= 2 * size else 0) + (ways[i + d] if 0 <= i + d <= 2 * size else 0) for i in range(2 * size + 1)]
        return F(sum(n for i, n in enumerate(ways) if abs(i - size) >= abs(sum(by))), 2 ** len(live))

    def contrast(name, group, first, second, key="success", most=None):
        cells, tally, base = [], [0] * 5, f"P tests {name}"
        for a, k in group:
            x, y = first(a), second(a)
            g = [(e % S, int(arm(x, k, e)[key]), int(arm(y, k, e)[key])) for e in range(min(N, most or N)) if has(x, k, e) and has(y, k, e)]
            d = [(s, p - q) for s, p, q in g]
            up, down = sum(p > q for _, p, q in g), sum(p < q for _, p, q in g)
            row, n = [len(g), sum(p for _, p, _ in g), sum(q for *_, q in g), down, up], up + down
            tally = [p + q for p, q in zip(tally, row)]
            put(f"{base} each {cell(a, k)}", **dict(zip(("n", "a", "b", "lost", "won"), row)), **dict(zip(("diff", "lo", "hi", "empty"), spread([(k, d)]))), p=min(1.0, 2 * sum(math.comb(n, i) for i in range(min(up, down) + 1)) / 2 ** n) if n else 1.0, flip=sign(d))
            cells.append((k, d))
        v = dict(zip(("diff", "lo", "hi", "empty"), spread(cells)))
        put(base, **dict(zip(("n", "a", "b", "lost", "won"), tally)), **v)
        return v
    grab, carry = CELLS[:3], CELLS[3:]
    at = lambda i, w: lambda a: arm_name(a, WHEN[a][i], w)
    begin = lambda a: f"start_{a}"
    T = {"一": contrast("一", grab, at(0, "again"), at(0, "walk"), most=FEW), "二": contrast("二", carry, at(0, "again"), at(0, "walk"), most=FEW), "三": contrast("三", grab, at(0, "again"), begin), "四": contrast("四", carry, at(0, "again"), begin), "五": contrast("五", CELLS, at(0, "again"), begin, "bump")}
    for i in (1, 2):
        for a, group in (("thing", grab), ("goal", carry)):
            for say, second in (("更新 − 冻结", at(i, "walk")), ("更新 − 一开始就挪好的", begin), ("更新 − 主要的更新", at(0, "again"))):
                T[i, a, say] = contrast(f"{LEVELS[i]} {PLACE[a]} {say}", group, at(i, "again"), second, most=FEW)
    contrast("碰倒别的 更新 − 冻结", CELLS, at(0, "again"), at(0, "walk"), "bump", FEW)
    ok = {i: T[i][end] is not None and (T[i][end] < line if end == "hi" else T[i][end] > line) for i, (end, line) in LINES.items()}
    out.update({f"P ok {i}": bool(v) for i, v in ok.items()} | {"P passed": all(ok.values())})

    # ================================================================ 每一格
    count = lambda g: {"n": len(g), "won": sum(x["success"] for x in g)}

    def tail(h, g, asked):
        v = [x["pushed"] for x in g if x["pushed"] is not None]
        out.update({f"{h} kind {y}": sum(x["kind"] == y for x in g) for y in KINDS} | {f"{h} five {y}": sum(x["five"] == y for x in g) for y in FIVE[1:]} | {f"{h} five 摆不成": asked - len(g)})
        out.update({f"{h} pushed": len(v), f"{h} pushed mid": half(v), f"{h} pushed far": sum(x >= 20 for x in v)})
        put(h, fell=sum(x["fell"] for x in g), bump=sum(x["bump"] for x in g), ever=sum(x["ever"] for x in g), back=sum(x["ever"] and not x["bump"] for x in g))
        for n in ("line", "stall"):
            put(h, **{n: sum(x[n] is not None for x in g), f"{n} won": sum(x[n] is not None and x["success"] for x in g)})
    for a, k in CELLS:
        c = cell(a, k)
        labels = [(f"{LEVELS[i]} {WAY[w]}", arm_name(a, t, w)) for i, t in enumerate(WHEN[a]) for w in WAY] + [(START, f"start_{a}"), (HERE, "here")]
        for label, w in labels:
            put(f"P won {c} {label}", **count(all_of(w, k)))
            put(f"P won {c} {label} 前", **count(all_of(w, k, FEW)))
        for i, t in enumerate(WHEN[a]):
            for w in WAY:
                h, g = f"P time {c} {LEVELS[i]} {w}", all_of(arm_name(a, t, w), k)
                lag, came, went = [x["lag"] for x in g if x["lag"] is not None], [x["arrive"] for x in g if x["arrive"] is not None], [x for x in g if x["pieces"]]
                slip = [x["drift"] for x in g if x["drift"] is not None]
                out.update({f"{h} n": len(g), f"{h} event": len(lag), f"{h} lag mid": half(lag), f"{h} lag nine": nine(lag), f"{h} in 5": sum(v <= 5 for v in lag), f"{h} in 10": sum(v <= 10 for v in lag), f"{h} started": len(went), f"{h} arrive": len(came), f"{h} arrive mid": half(came), f"{h} missed": sum(x["arrive"] is None for x in went), f"{h} drift": max(slip) if slip else None, f"{h} drifted": sum(v >= 0.1 for v in slip)}
                           | {f"{h} why {y}": sum(x["why"] == y for x in g) for y in STOPS} | {f"{h} robot": sum(x["robot"] for x in g), f"{h} other": sum(x["other"] for x in g), f"{h} both": sum(x["line"] is not None and x["stall"] is not None for x in g)})
                out.update({f"{h} one {y}": sum(y in x["one"] for x in g) for y in ARMS} | {f"{h} two {y}": sum(bool(x["lift"]) and y in x["two"] for x in g) for y in ARMS} | {f"{h} lifted": sum(bool(x["lift"]) for x in g)})
                if w == "again":
                    d, news = [x for x in g if x["door"]], [x["news"] for x in g]
                    out.update({f"{h} door {y}": sum(x["door"][1] == y for x in d) for y in SHUTS} | {f"{h} door open": len(g) - len(d), f"{h} door mid": half([x["door"][0] for x in d]), f"{h} through": sum(x["through"] == 10 for x in d), f"{h} half way": sum(0 < x["through"] < 10 for x in d), f"{h} before": sum(x["through"] == 0 for x in d), f"{h} news mid": half(news), f"{h} news max": max(news) if news else None, f"{h} news none": news.count(0)})
                tail(h, g, N if (i, w) == (0, "again") else FEW)
        tail(f"P time {c} start", all_of(f"start_{a}", k), N)
        put(f"P time {c} start", n=len(all_of(f"start_{a}", k)))
        if a == "thing":                                            # 滑满了、没碰着、没自己走掉的，滑完离 N 一开始挪好的地方多远
            v = [1000 * math.dist(A[w, k, e][1]["end"][:2], A["start_thing", k, e][1]["start"][:2]) for e in range(N) for t in WHEN[a] for w in (arm_name(a, t, "again"), arm_name(a, t, "walk")) if has(w, k, e) for x in [arm(w, k, e)] if x["pieces"] == 10 and not x["robot"] and not x["other"] and x["drift"] < 0.1]
            put(f"P landed {c}", n=len(v), mid=half(v), max=max(v) if v else None)
        # 路上碰着什么；连着碰得最久的：和一开始就挪好的配一遍，和冻结的配一遍
        for how, w2, n in (("对一开始就挪好的", f"start_{a}", N), ("对冻结", arm_name(a, WHEN[a][0], "walk"), FEW)):
            w1 = arm_name(a, WHEN[a][0], "again")
            P = [(e, arm(w1, k, e), arm(w2, k, e)) for e in range(n) if has(w1, k, e) and has(w2, k, e)]
            up, h = [(x, y) for _, x, y in P if x["lift"] and y["lift"]], f"P road {how} {c}"
            put(f"{h} 第一段", n=len(P))
            put(f"{h} 第二段", n=len(up), 空的=[sum(x["empty"] for x, _ in up), sum(y["empty"] for _, y in up)], 只有更新拿起来过=sum(bool(x["lift"]) and not y["lift"] for _, x, y in P), 只有另一支拿起来过=sum(not x["lift"] and bool(y["lift"]) for _, x, y in P), 都没拿起来过=sum(not x["lift"] and not y["lift"] for _, x, y in P))
            put(f"{h} 手里的", n=len(up))
            for part, g, n_, kinds in (("第一段", [p[1:] for p in P], "one", ARMS), ("第二段", up, "two", ARMS), ("手里的", up, "held", HELD[k])):
                for w in kinds:
                    v = [(w in x[n_], w in y[n_]) for x, y in g]
                    put(f"{h} {part} {w}", both=v.count((True, True)), more=v.count((True, False)), less=v.count((False, True)))
            found = [(e, part, w, x[key][w], y[key][w], x["success"], y["success"]) for e, x, y in P for part, key in (("第一段", "run one"), ("第二段", "run two")) for w in ARMS if x[key] and y[key] and w in x[key] and w in y[key]]
            found.sort(key=lambda v: (-max(v[3][0], v[4][0]), v[0], v[1], ARMS.index(v[2])))
            out[f"P long {how} {c}"] = [[e, part, w, "一样长" if p[0] == q[0] else "更新" if p[0] > q[0] else "另一支", p, q, s, t] for e, part, w, p, q, s, t in found[:3]]
    # 酒瓶：方向照公式另算，取的是 N 那一局试到的最后一个
    side = {}
    for e in range(N):
        if has("start_thing", 2, e):
            side[e] = 50 * math.sin(2 * math.pi * TURN[2, e, 0, len(load(n_of("thing", 2, e))[0]["placed"]["tries"]) - 1])
    hit = lambda x: "柜子" in x["one"] or "酒架" in x["one"]
    for name, group in (("往 −y 15 毫米以上", [e for e, v in side.items() if v <= -15]), ("其余的", [e for e, v in side.items() if v > -15]), ("合起来", list(side))):
        for label, w in [(f"{LEVELS[i]} {WAY[w]}", arm_name("thing", t, w)) for i, t in enumerate(WHEN["thing"]) for w in WAY] + [(START, "start_thing")]:
            v = [arm(w, 2, e) for e in group if has(w, 2, e)]
            put(f"P bottle {name} {label}", n=len(v), 做成=sum(x["success"] for x in v), 先碰过=sum(hit(x) for x in v), 碰过没做成=sum(hit(x) and not x["success"] for x in v))
    pair = lambda x: [x["pieces"], x["first"]]
    out["P uneven"] = [[cell(a, k), LEVELS[i], e, pair(arm(p, k, e)), pair(arm(q, k, e))] for a, k in CELLS for i, t in enumerate(WHEN[a]) for p, q in [(arm_name(a, t, "again"), arm_name(a, t, "walk"))] for e in range(N) if has(p, k, e) and has(q, k, e) and pair(arm(p, k, e)) != pair(arm(q, k, e))]
    out["P still"] = [[k, e, *v] for (k, e), x in quiet.items() for v in x[1]["news"]]

    # ================================================================ 预测
    d, late = {i: T[i]["diff"] for i in LINES}, T[2, "thing", "更新 − 主要的更新"]["diff"]
    told = {k: out[f"P time {cell('thing', k)} 主要的 again line"] for k in (1, 2, 7)}
    share = F(100 * told[2], sum(told.values())) if sum(told.values()) else None

    def say(*need):
        """need：真假，或者 (数, 下, 上)。"""
        if any(isinstance(x, tuple) and x[0] is None for x in need):
            return "不可判"
        return "成立" if all(F(x[1]) <= x[0] <= F(x[2]) if isinstance(x, tuple) else x for x in need) else "不成立"
    wine = "不成立" if share is None else say((share, 80, 100))
    drop = None if late is None else -late
    judge = {"Claude": (("一", 1, "42", "65"), ("二", 1, "48", "75"), ("三", 1, "-3.5", "2"), ("四", 1, "-4.5", "1"), ("五", 1, "-1.5", "1.5")), "Astra": (("一", 1, "31", "62"), ("二", 1, "34", "66"), ("三", 1, "-3", "2"), ("四", 0, "-10", "-2"), ("五", 1, "-0.8", "1.5"))}
    for who, v in judge.items():
        out.update({f"预测 {who} {n + 1}": say(bool(ok[i]) == bool(want), (d[i], lo, hi)) for n, (i, want, lo, hi) in enumerate(v)})
        out.update({f"预测 {who} 6": say((drop, *((12, 40) if who == "Claude" else (14, 36)))), f"预测 {who} 7": wine})
    word = lambda v: [v.numerator, v.denominator] if isinstance(v, F) else [word(x) for x in v] if isinstance(v, (list, tuple)) else v
    arms = {f"{w} #{k} {e}": None if v is None else [v[0][c] for c in BASIC] + [v[0].get(c) for c in MINE] for (w, k, e), v in A.items()}
    print(json.dumps({"数": {n: word(v) for n, v in out.items()}, "支": arms | {f"旧 {w}_{a} #{k} {e}": v for (w, a, k, e), v in old.items()}}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
