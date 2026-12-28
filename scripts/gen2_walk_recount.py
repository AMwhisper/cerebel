"""边走边对（N）：另写的一份重算（docs/gen2/walk.md 第 6 节第 4、8 条和登记）。只用 numpy 和标准库，不导入 cerebel：从 N、J 原始的逐步记录重算报表里的每一个数，和报表用的程序各写各的。

    python scripts/gen2_walk_recount.py runs/gen2_walk      # 打印一个 JSON：{数: {名字: 数}, 支: {…逐局逐支}, 对: {…逐对的 G}, 粗查: {过了线的那几局: 第几步}}；gen2_walk.py verify 会叫它，并逐个比
事件、账都自己数：账从策略原来的命令、偏差、真的状态一步一步重算，不看记录里写的 B、S、第几步换；挪了多少照公式和试了几个方向另算；做没做成、碰没碰着都看逐步的。
区间：每次重抽、每一格的分子分母都是整数，通分以后全是整数，排序、插值、判过不过线都不用浮点数。分数写成 [分子, 分母]。
"""
import argparse
import json
import math
from fractions import Fraction as F
from multiprocessing import Pool
from pathlib import Path

import numpy as np

NAMES = ["akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"]      # state_obj_pos 的次序，读的时候核
COOK, SHELF = "flat_stove_1_cook_region", "wooden_cabinet_1_top_side"
JOB = {1: (0, ("site", COOK), (-89.64, -0.62), (-260.24, 210.23)), 2: (2, ("site", SHELF), (-200.37, -49.06), (25.98, -255.14)), 7: (1, ("obj", 0), (-49.70, 130.59), (-85.62, 1.56)), 9: (0, ("obj", 3), (-90.76, -0.09), (48.57, -19.22))}      # 要抓第几样，目的地，两个老地方（毫米）
WHERE = {"here": (1, 2, 7, 9), "thing": (1, 2, 7), "goal": (7, 9)}
CELLS = [(a, k) for a, ks in WHERE.items() for k in ks]
WAYS = ("walk", "align", "now", "stop")
SAY = {"walk": "边走边对", "align": "对准", "now": "现在", "stop": "只停"}
FIVE = ("摆不成", "没合过爪", "合了没拿起来", "拿起来没张过爪", "拿起来又张过爪")
KINDS = ("没拿起来", "中途掉了", "放偏了", "别的")
BIG = (("wooden_cabinet_1_", "柜子"), ("wine_rack_1_", "酒架"), ("flat_stove_1_", "炉子"))
ARMS = ("柜子", "酒架", "炉子", "别的东西")
HELD = {1: (*ARMS, "桌子"), 9: (*ARMS, "目的地", "桌子"), 7: ("目的地",), 2: ("别的东西",)}
LINES = {"一": ("thing", "align", "success", "lo", -5), "二": ("goal", "align", "success", "lo", -5), "三": ("here", "now", "success", "lo", -3), "四": (None, "align", "bump", "hi", 2)}
cell = lambda a, k: f"{a} #{k}"


def load(path):
    with np.load(path) as z:
        m = json.loads(str(z["meta"]))
        if m.get("nowhere"):
            return m, None
        if m["state_objects"] != NAMES:
            raise ValueError("次序变了")
        r = {c: z[c] for c in ("action_cmd", "held", "own", "state_eef_pos", "state_obj_pos", "state_obj_quat", "state_site_pos", "state_gripper_qpos", "contact_bodies", "contact_mask", "cap_bodies", "cap_contact_step", "cap_contact_body")}
        r["raw"] = z["walk_raw"] if "walk_raw" in z.files else None
        return m, r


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


def book(r, X, Y, old, high):
    """账：一步一步重算。只用普通的数，不用数组。"""
    raw, grip, wide = r["raw"].astype(float).tolist(), r["action_cmd"][:, 6].tolist(), (r["state_gripper_qpos"][:, 0] - r["state_gripper_qpos"][:, 1]).tolist()
    unit, T = 0.27 * 0.05, len(raw)
    aim = first = [X[0][i] - old[0][i] / 1000 for i in (0, 1)]
    B, w, S, later, change, stop, tally = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], None, None, None, [0, 0, 0]
    path = []
    for s in range(1, T + 1):
        x = raw[s - 1]
        if change and not stop and x[6] < 0:
            stop = s
        owe, add = [aim[i] - B[i] for i in (0, 1)], [0.0, 0.0]
        if not stop and math.hypot(*owe) > 1e-9:
            u = [v / unit for v in owe]
            size = math.hypot(*u)
            tally[0] += 1
            if size > 0.4:
                tally[1] += 1
                u = [v * (0.4 / size) for v in u]
            base = [min(1.0, max(-1.0, x[i])) for i in (0, 1)]
            if max(abs(base[i] + u[i]) for i in (0, 1)) > 1:
                tally[2] += 1
            add = [min(1.0, max(-1.0, base[i] + u[i])) - base[i] for i in (0, 1)]
        B = [B[i] + unit * add[i] for i in (0, 1)]
        w = [0.6 * w[i] + 0.4 * (unit * add[i]) for i in (0, 1)]
        S = [S[i] + w[i] for i in (0, 1)]
        if not change and grip[s - 1] > 0 and high[s] > 0.03 and wide[s] >= 0.002:
            change, later = s, [Y[s][i] - old[1][i] / 1000 for i in (0, 1)]
            aim = later
        path.append((B, S))
    gap = lambda s, which, to: math.dist(path[s - 1][which] if s else (0.0, 0.0), to)      # 走完第 s 步以后还差多少
    first_at = lambda steps, ok: next((s for s in steps if ok(s)), None)
    out = {"changed": change, "over": stop, "B1": first_at(range(1, (change or T) + 1), lambda s: gap(s, 0, first) <= 1e-9), "S1": first_at(range((change or T) + 1), lambda s: gap(s, 1, first) < 0.001), "B2": None, "S2": None}
    if change:
        for key, which, ok in (("B2", 0, lambda v: v <= 1e-9), ("S2", 1, lambda v: v < 0.001)):
            s = first_at(range(change, T + 1), lambda s, which=which, ok=ok: ok(gap(s, which, later)))
            out[key] = None if s is None else s - change
    return out, lambda s: 1000 * gap(s - 1, 1, first), lambda s: 1000 * gap(s - 1, 1, later), tally


def one(job):
    """一支。"""
    path, k = job
    if path is None:
        return "没有问"
    m, r = load(path)
    if r is None:
        return None
    g, (sort, where), *old = JOB[k]
    goal = where if sort == "obj" else None
    H, O, Q, c, T = r["state_eef_pos"], r["state_obj_pos"], r["state_obj_quat"], r["action_cmd"][:, 6].tolist(), len(r["held"])
    X, Y = O[:, g], O[:, where] if sort == "obj" else r["state_site_pos"][:, m["state_sites"].index(where)]
    high = (O[:, g, 2] - O[0, g, 2]).tolist()
    shut = next((s for s in range(1, T + 1) if c[s - 1] > 0), None)
    up = next((s for s in range(1, T + 1) if c[s - 1] > 0 and high[s] > 0.03), None)
    wide = (r["state_gripper_qpos"][:, 0] - r["state_gripper_qpos"][:, 1]).tolist()
    firm = next((s for s in range(1, T + 1) if c[s - 1] > 0 and high[s] > 0.03 and wide[s] >= 0.002), None)
    let = up and next((s for s in range(up + 1, T + 1) if c[s - 1] < 0), None)
    own = [i for i, v in enumerate(r["own"].tolist()) if v == 1]
    apart = X - H
    fell = bool(up) and any(math.dist(apart[s], apart[up]) > 0.08 for s in range(up + 1, let or T + 1))
    # 碰倒别的
    rest, over = [i for i in range(4) if i not in (g, goal)], np.zeros(T + 1, bool)
    for i in rest:
        (x0, y0, z0, w0), q = Q[0, i], Q[:, i]
        dx = q[:, 3] * -x0 + q[:, 0] * w0 + q[:, 1] * -z0 - q[:, 2] * -y0      # 后来的朝向 × 起始朝向的逆：绕水平轴转了多少
        dy = q[:, 3] * -y0 + q[:, 1] * w0 + q[:, 2] * -x0 - q[:, 0] * -z0
        over |= (np.sqrt(((O[:, i] - O[0, i]) ** 2).sum(1)) * 1000 >= 20) | (np.degrees(2 * np.arcsin(np.clip(np.hypot(dx, dy), 0, 1))) >= 30)
    # 接触
    body, robot = [str(b) for b in r["cap_bodies"]], ("robot0", "gripper0")
    hits = [(int(s) + 1, body[j] if body[i].startswith(robot) else body[i]) for s, (i, j) in zip(r["cap_contact_step"], r["cap_contact_body"].tolist()) if body[i].startswith(robot) != body[j].startswith(robot)]
    met = lambda a, b: [w for w in ARMS if any(a < s < b and kind_of(x, g, goal) == w for s, x in hits)]      # 第 a 步以后、第 b 步以前
    two = held = None
    if up:
        end, held = let or T + 1, []
        two = met(up, end)
        for n, name in enumerate(str(b) for b in r["contact_bodies"]):
            if r["contact_mask"][up: end - 1, n].any() and not name.startswith(robot):
                held.append(kind_of(name, g, goal) if g == 0 else ("目的地" if goal == 0 else "别的东西") if name == f"{NAMES[g]}_main" else "")
        held = [w for w in HELD[k] if w in held]
    flat = lambda p, q: 1000 * math.dist(p[:2], q[:2])
    out = {"success": bool(own), "at": own[0] + 1 if own else None, "close": shut, "lift": up, "leave": let, "five": FIVE[4 if let else 3 if up else 2 if shut else 1], "kind": None if own else KINDS[0 if not up else 1 if fell else 2 if let else 3], "fell": fell, "reach": flat(H[shut - 1], X[shut - 1]) if shut else None, "gap": flat(X[let - 1], Y[let - 1]) if let else None,
           "bump": bool(over[-1]), "ever": bool(over.any()), "pushed": None if goal is None else 1000 * math.dist(O[-1, goal], O[0, goal]), "one": met(0, shut or T + 1), "two": two, "held": held, "empty": bool(up and let == up + 1), "narrow": firm != up}
    extra = {"X": X[0, :2].tolist(), "Y": Y[0, :2].tolist(), "H close": H[shut - 1, :2].tolist() if shut else None, "H leave": H[let - 1, :2].tolist() if let else None, "tries": len(m["placed"]["tries"])}
    if m["way"] == "walk":
        b, near, late, tally = book(r, X.tolist(), Y.tolist(), old, high)
        out |= b | {"short close": near(shut) if shut else None, "short open": late(b["over"]) if b["over"] else None, "adding": tally[0], "full": tally[1], "cut": tally[2]}
    return out, extra


def g_of(a, x, y):
    """跟着走：x 挪了的，y 同一种做法的原位。"""
    (p, e), (q, f) = x, y
    if a == "thing" and not (p["close"] and q["close"]):
        return "有一局没合过爪"
    if a == "goal" and not (p["lift"] and q["lift"]):
        return "有一局没提起来"
    if a == "goal" and not (p["leave"] and q["leave"]):
        return "有一局没张过爪"
    what, at = ("X", "H close") if a == "thing" else ("Y", "H leave")
    d, v = ([e[z][i] - f[z][i] for i in (0, 1)] for z in (what, at))
    return (d[0] * v[0] + d[1] * v[1]) / (d[0] ** 2 + d[1] ** 2)


def rough(path):
    """控制器收到的目标，和照记录里的手、实发的命令算的，哪几步有一轴差到了 2 毫米。"""
    with np.load(path) as z:
        if "goal_pos" not in z.files:
            return []
        G, H, C = z["goal_pos"].tolist(), z["state_eef_pos"].tolist(), z["action_cmd"].tolist()
    return [s + 1 for s in range(len(G)) if max(abs(G[s][i] - H[s][i] - C[s][i] / 20) for i in range(3)) >= 0.002]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--j", default="runs/gen2_align")
    for n, v in (("starts", 50), ("draws", 10_000), ("n", 400), ("old", 200)):
        ap.add_argument(f"--{n}", type=int, default=v)
    z = ap.parse_args()
    if not Path(z.root).is_dir():
        raise SystemExit(f"没有 {z.root}")
    S, D, N, OLD, out = z.starts, z.draws, z.n, z.old, {}
    jobs = {}
    for a, k in CELLS:
        for e in range(N):
            for w in WAYS:
                few = w == "stop" or w == "now" and a != "here"
                if w == "stop" and a != "here" or few and e >= OLD:
                    continue
                home = f"{z.root}/walk" if w == "walk" else f"{z.root}/align" if a != "here" and w == "align" and e >= OLD else f"{z.j}/{'here' if a == 'here' else 'moved'}"
                jobs[a, w, k, e] = f"{home}/steps/{a}_{w}_i{k:02d}_ep{e:03d}.npz"
    with Pool(12) as pool:
        R = dict(zip(jobs, pool.map(one, [(p, i[2]) for i, p in jobs.items()], 8)))
        mine = sorted(p for b in ("off", "walk") for p in Path(z.root, b).rglob("*.npz"))
        over_ = {str(p.relative_to(z.root)): v for p, v in zip(mine, pool.map(rough, mine, 16)) if v}
    turn = np.random.default_rng(20270401).random((11, 400, 2, 10)) * 2 * math.pi
    pick = np.random.default_rng(20270702).integers(0, S, (D, 4, S))
    many = np.stack([(pick == s).sum(2) for s in range(S)], 2)      # 每次重抽、每条指令，每个起点抽到几次
    has = lambda a, w, k, e: R.get((a, w, k, e)) is not None        # 有这一支，而且摆得成
    arm = lambda a, w, k, e: R[a, w, k, e][0]
    half = lambda v: float(np.median(v)) if len(v) else None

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
            w = many[:, WHERE["here"].index(k)]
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
        size = sum(map(abs, by))
        ways, live = [0] * (2 * size + 1), [d for d in by if d]
        ways[size] = 1
        for d in live:
            ways = [(ways[i - d] if 0 <= i - d <= 2 * size else 0) + (ways[i + d] if 0 <= i + d <= 2 * size else 0) for i in range(2 * size + 1)]
        return F(sum(n for i, n in enumerate(ways) if abs(i - size) >= abs(sum(by))), 2 ** len(live))

    def contrast(name, places, w, key="success", most=None, home=None):
        """边走边对 − w。home：后者取哪个场景的。"""
        cells, tally, base = [], [0] * 5, f"N tests {name}"
        for a, k in CELLS:
            if a not in places:
                continue
            g = [(e % S, int(arm(a, "walk", k, e)[key]), int(arm(home or a, w, k, e)[key])) for e in range(min(N, most or N)) if has(a, "walk", k, e) and has(home or a, w, k, e)]
            d = [(s, x - y) for s, x, y in g]
            up, down = sum(x > y for _, x, y in g), sum(x < y for _, x, y in g)
            row, n = [len(g), sum(x for _, x, _ in g), sum(y for *_, y in g), down, up], up + down
            tally = [x + y for x, y in zip(tally, row)]
            v = spread([(k, d)])
            put(f"{base} each {cell(a, k)}", **dict(zip(("n", "a", "b", "lost", "won"), row)), **dict(zip(("diff", "lo", "hi", "empty"), v)), p=min(1.0, 2 * sum(math.comb(n, i) for i in range(min(up, down) + 1)) / 2 ** n) if n else 1.0, flip=sign(d))
            cells.append((k, d))
        v = dict(zip(("diff", "lo", "hi", "empty"), spread(cells)))
        put(base, **dict(zip(("n", "a", "b", "lost", "won"), tally)), **v)
        return v
    T, ok, everywhere = {}, {}, ("here", "thing", "goal")
    for i, (a, w, key, end, line) in LINES.items():
        T[i] = contrast(i, (a,) if a else everywhere, w, key)
        ok[i] = T[i][end] is not None and (T[i][end] < line if end == "hi" else T[i][end] > line)
    for name, a, w, most, home in (("原位对对准", "here", "align", None, None), ("原位对只停", "here", "stop", OLD, None), ("挪抓对现在", "thing", "now", OLD, None), ("挪放对现在", "goal", "now", OLD, None), ("J 1a", "thing", "now", OLD, "here"), ("J 2a", "goal", "now", OLD, "here")):
        T[name] = contrast(name, (a,), w, most=most, home=home)
    out.update({f"N ok {i}": bool(v) for i, v in ok.items()} | {"N passed": all(ok.values())} | {f"N J {i}": bool(T[c]["lo"] is not None and T[c]["lo"] > v) for i, c, v in (("1a", "J 1a", -10), ("1b", "挪抓对现在", 0), ("2a", "J 2a", -10), ("2b", "挪放对现在", 0), ("3", "三", -5))})

    # ================================================================ 每一格
    G = {(a, w, k, e): g_of(a, R[a, w, k, e], R["here", w, k, e]) for a, k in CELLS if a != "here" for w in ("walk", "align") for e in range(N) if has(a, w, k, e) and has("here", w, k, e)}
    nine = lambda v: float(np.quantile(v, 0.9)) if len(v) else None
    mean, far, over = {}, 0, 0
    for a, k in CELLS:
        c, ids = cell(a, k), range(N)
        A = {w: [arm(a, w, k, e) for e in ids if has(a, w, k, e)] for w in WAYS}
        # 做成、用了几步
        h = f"N won {c}"
        put(h, asked=N, lost=sum(not has(a, "walk", k, e) for e in ids))
        for w in WAYS:
            if any((a, w, k, e) in R for e in ids):
                put(f"{h} {w}", n=len(A[w]), won=sum(x["success"] for x in A[w]), steps=half([x["at"] for x in A[w] if x["at"]]))
        for w, part in (("前半", range(OLD)), ("后半", range(OLD, N))) if a != "here" else ():
            v = [arm(a, "align", k, e)["success"] for e in part if has(a, "align", k, e)]
            put(f"{h} 对准 {w}", n=len(v), won=sum(v))
        for w in ("align", "now"):
            v = [arm(a, "walk", k, e)["at"] - arm(a, w, k, e)["at"] for e in ids if has(a, "walk", k, e) and has(a, w, k, e) and arm(a, "walk", k, e)["at"] and arm(a, w, k, e)["at"]]
            put(f"{h} 步 减{SAY[w]}", n=len(v), mid=half(v))
        # 账
        h, g = f"N ledger {c}", A["walk"]
        yes = [x for x in g if x["changed"]]
        col = lambda n, g=g: [x[n] for x in g if x[n] is not None]
        put(h, n=len(g), changed=len(yes), over=len(col("over")), adding=sum(col("adding")), full=sum(col("full")), cut=sum(col("cut")), both=sum(bool(x["changed"] and x["lift"]) for x in g))
        out.update({f"{h} over at": half(col("over")), f"{h} over not leave": sum(bool(x["over"]) and x["over"] != x["leave"] for x in g), f"{h} short open far": sum(v > 5 for v in col("short open")), f"{h} same step": sum(bool(x["changed"]) and x["changed"] == x["lift"] for x in g), f"{h} only J": sum(not x["changed"] and bool(x["lift"]) for x in g), f"{h} only mine": sum(bool(x["changed"]) and not x["lift"] for x in g)}
                   | {f"{h} {n} mid": half(col(n)) for n in ("B1", "S1", "B2", "S2")} | {f"{h} {n} missed": sum(x[n] is None for x in (g if n[1] == "1" else yes)) for n in ("B1", "S1", "B2", "S2")} | {f"{h} {n} {t}": f(col(n)) for n in ("short close", "short open") for t, f in (("mid", half), ("nine", nine))})
        if a != "here":
            far, over = far + out[f"{h} short open far"], over + len(col("over"))
        # 跟着走，没做成的，碰倒的
        for w in ("walk", "align"):
            h, g = f"N follow {c} {w}", A[w]
            if a != "here":
                v = [(e % S, G[a, w, k, e]) for e in ids if (a, w, k, e) in G]
                use = [(s, x) for s, x in v if not isinstance(x, str)]
                put(f"{h} G", n=len(use), starts=len({s for s, _ in use}), mean=None, ci=None, empty=0)
                out.update({f"{h} G out {y}": sum(x == y for _, x in v) for y in {x for _, x in v if isinstance(x, str)}})
                if use:
                    t, b = np.zeros(S), np.zeros(S)
                    for s, x in use:
                        t[s] += x
                        b[s] += 1
                    q = many[:, WHERE["here"].index(k)]
                    t, b = q @ t, q @ b
                    put(f"{h} G", mean=sum(x for _, x in use) / len(use), empty=int((b == 0).sum()))
                    if b.all():
                        v = np.sort(t / b)
                        out[f"{h} G ci"] = [float(v[int(p * (D - 1))] + (p * (D - 1) - int(p * (D - 1))) * (v[min(int(p * (D - 1)) + 1, D - 1)] - v[int(p * (D - 1))])) for p in (0.025, 0.975)]
                mean[a, k, w] = out[f"{h} G mean"]
            for n in ("reach", "gap"):
                v = [x[n] for x in g if x[n] is not None]
                put(f"{h} {n}", n=len(v), mid=half(v), nine=nine(v))
            out.update({f"{h} kind {y}": sum(x["kind"] == y for x in g) for y in KINDS} | {f"{h} five {y}": sum(x["five"] == y for x in g) for y in FIVE[1:]} | {f"{h} five 摆不成": N - len(g)})
            v = [x["pushed"] for x in g if x["pushed"] is not None]
            put(h, fell=sum(x["fell"] for x in g), bump=sum(x["bump"] for x in g), ever=sum(x["ever"] for x in g), back=sum(x["ever"] and not x["bump"] for x in g))
            put(f"{h} pushed", n=len(v), mid=half(v), far=sum(x >= 20 for x in v))
        # 路上碰着什么
        P = [(arm(a, "walk", k, e), arm(a, "align", k, e)) for e in ids if has(a, "walk", k, e) and has(a, "align", k, e)]
        up = [(x, y) for x, y in P if x["lift"] and y["lift"]]
        h = f"N road {c}"
        put(f"{h} 第一段", n=len(P))
        put(f"{h} 第二段", n=len(up), 空的=[sum(x["empty"] for x, _ in up), sum(y["empty"] for _, y in up)], 只有边走边对拿起来过=sum(bool(x["lift"]) and not y["lift"] for x, y in P), 只有对准拿起来过=sum(not x["lift"] and bool(y["lift"]) for x, y in P), 都没拿起来过=sum(not x["lift"] and not y["lift"] for x, y in P))
        put(f"{h} 手里的", n=len(up))
        for part, g, n, kinds in (("第一段", P, "one", ARMS), ("第二段", up, "two", ARMS), ("手里的", up, "held", HELD[k])):
            for w in kinds:
                v = [(w in x[n], w in y[n]) for x, y in g]
                put(f"{h} {part} {w}", both=v.count((True, True)), more=v.count((True, False)), less=v.count((False, True)))
    # 酒瓶：挪的方向照公式另算，取的是试到的最后一个
    B = [(50 * math.sin(turn[2, e, 0, R["thing", "walk", 2, e][1]["tries"] - 1]), arm("thing", "walk", 2, e), arm("thing", "align", 2, e)) for e in range(N) if has("thing", "walk", 2, e) and has("thing", "align", 2, e)]
    hit = lambda x: "柜子" in x["one"] or "酒架" in x["one"]
    for name, g in (("往 −y 15 毫米以上", [x for x in B if x[0] <= -15]), ("其余的", [x for x in B if x[0] > -15]), ("合起来", B)):
        h = f"N bottle {name}"
        out[f"{h} n"] = len(g)
        for i, w in ((1, "边走边对"), (2, "对准")):
            out.update({f"{h} {w} 做成": sum(x[i]["success"] for x in g), f"{h} {w} 先碰过": sum(hit(x[i]) for x in g), f"{h} {w} 碰过没做成": sum(hit(x[i]) and not x[i]["success"] for x in g)})
        out.update({f"{h} 多出来的": sum(hit(x) and not hit(y) for _, x, y in g), f"{h} 没有了的": sum(hit(y) and not hit(x) for _, x, y in g)})

    # ================================================================ 预测
    share, avg = F(100 * far, over) if over else None, {}
    for a in ("thing", "goal"):
        v = [mean[a, k, "walk"] for k in WHERE[a]]
        avg[a] = None if None in v else sum(map(F, v)) / len(v)
    d, wine = {i: T[i]["diff"] for i in LINES}, out["N tests 一 each thing #2 diff"]
    within = lambda v, lo, hi: F(lo) <= v <= F(hi)

    def say(*need):
        """need：真假，或者 (数, 下, 上)。"""
        if any(isinstance(x, tuple) and x[0] is None for x in need):
            return "不可判"
        return "成立" if all(within(*x) if isinstance(x, tuple) else x for x in need) else "不成立"
    out.update({f"预测 {n}": v for n, v in {"Claude 1": say(ok["一"], (d["一"], "-2.5", "2.5")), "Claude 2": say(ok["二"], (d["二"], "-3", "3")), "Claude 3": say(ok["三"], (d["三"], "0.5", "4.5")), "Claude 4": say(ok["四"], (d["四"], "-1", "1.5")), "Claude 5": say((share, "0", "5")), "Claude 6": say((avg["thing"], "0.95", "1.08"), (avg["goal"], "0.88", "1.02")), "Claude 7": say((wine, "-6", "6")),
                                            "Astra 1": say(not ok["一"], (d["一"], "-5.5", "1.5")), "Astra 2": say(not ok["二"], (d["二"], "-6", "2")), "Astra 3": say(ok["三"], (d["三"], "-2", "3")), "Astra 4": say(ok["四"], (d["四"], "-0.5", "2.5")), "Astra 5": say((share, "0", "8")), "Astra 6": say((avg["thing"], "0.88", "1.08"), (avg["goal"], "0.76", "1.04")), "Astra 7": say((wine, "-12", "4"))}.items()})
    word = lambda v: [v.numerator, v.denominator] if isinstance(v, F) else [word(x) for x in v] if isinstance(v, (list, tuple)) else v
    keys = ("changed", "over", "B1", "S1", "B2", "S2", "short close", "short open", "adding", "full", "cut")
    arms = {f"{a}_{w} #{k} {e}": None if v is None else [x for n, x in v[0].items() if n not in keys] + [v[0].get(n) for n in keys] for (a, w, k, e), v in R.items()}
    print(json.dumps({"数": {n: word(v) for n, v in out.items()}, "支": arms, "对": {f"{a}_{w} #{k} {e}": v for (a, w, k, e), v in G.items()}, "粗查": over_}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
