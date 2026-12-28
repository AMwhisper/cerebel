"""看偏（K）：另写的一份重算（docs/gen2/blur.md 第 6 节第 4、6、7 条）。只用 numpy 和标准库，不导入 cerebel：从 K 和 J 原始的逐步记录重算报表里的每一个数，和报表用的程序各写各的。

    python scripts/gen2_blur_recount.py runs/gen2_blur runs/gen2_align      # 打印一个 JSON：{数: {名字: 数}, 逐局: {支 #几 编号: […]}}；gen2_blur.py verify 会叫它，并逐个比
停在哪几步只看逐步的 held 那一列；想挪多少从真的位置、重新生成的偏、手真的挪了多少另算；做没做成、碰没碰到、掉没掉都自己数，一律用真的位置。不看记录里写的 moves、looks、bias、success。
"""
import argparse
import json
import math
from fractions import Fraction as F
from multiprocessing import Pool
from pathlib import Path

import numpy as np

NAMES = ["akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"]      # state_obj_pos 的次序，读的时候核
SITE = {"cabinet": 0, "stove": 4}                                   # 目的地是设施的：标记点第几个
JOB = {1: (0, "stove", 0, 5), 2: (2, "cabinet", 2, 4), 7: (1, 0, 1, 0), 9: (0, 3, 0, 3)}      # 要抓的第几样，目的地（设施，或者第几样），角度表里各是第几列
OLD = {1: ((-89.64, -0.62), (-260.24, 210.23)), 2: ((-200.37, -49.06), (25.98, -255.14)), 7: ((-49.70, 130.59), (-85.62, 1.56)), 9: ((-90.76, -0.09), (48.57, -19.22))}      # 毫米
COLUMN = {7: "cream_cheese_1_main", 9: "plate_1_main"}              # contact_mask 以碗为一边：#7 看奶酪，#9 看盘子
KIND = ["没拿起来", "中途掉了", "放偏了", "别的"]
FOUR, THREE, TWO = (1, 2, 7, 9), (1, 2, 7), (7, 9)
WHO = {"here": FOUR, "thing": THREE, "goal": TWO}
PLAN = [("here", "all", 10, 400), ("here", "all", 15, 400), ("here", "all", 20, 200), ("here", "thing", 20, 100), ("here", "goal", 20, 100), ("thing", "all", 10, 50), ("thing", "all", 15, 50), ("thing", "all", 20, 100), ("goal", "all", 10, 50), ("goal", "all", 15, 50), ("goal", "all", 20, 100)]
NOPE = "有一局没合过爪"


def lean(q0, q1):
    """把起始时的竖直方向刻在东西上，后来它和竖直差几度。"""
    def turn(q, v):
        u, s = np.array(q[:3]), q[3]
        return v + 2 * np.cross(u, np.cross(u, v) + s * v)
    now = turn(q1, turn([-q0[0], -q0[1], -q0[2], q0[3]], np.array([0.0, 0.0, 1.0])))
    return math.degrees(math.atan2(math.hypot(now[0], now[1]), now[2]))


def look(path, k, way, bias):
    """一个文件 → 要用的数。bias：要抓的、目的地各偏多少（毫米）；J 的是 0。"""
    with np.load(path) as z:
        m = json.loads(str(z["meta"]))
        r = {c: z[c] for c in z.files if c in ("action_cmd", "held", "own", "contact_mask", "contact_bodies", "cap_bodies", "cap_contact_step", "cap_contact_body") or c.startswith("state_")}
    if m.get("nowhere") or m["state_objects"] != NAMES or not m["state_sites"][4].startswith("flat_stove_1_cook") or not m["state_sites"][0].startswith("wooden_cabinet_1_top_side"):
        raise ValueError("没有轨迹，或者次序变了")               # 在子进程里：用 SystemExit 退出，进程池会一直等
    i, to, _, _ = JOB[k]
    hand, thing, T = r["state_eef_pos"], r["state_obj_pos"][:, i], len(r["held"])
    fixed = isinstance(to, str)
    dest = r["state_site_pos"][:, SITE[to]] if fixed else r["state_obj_pos"][:, to]
    grip, halt = r["action_cmd"][:, 6], r["held"] > 0
    n = [0]                                                         # n[s]：第 s 步做完时走过几个任务步
    for h in halt:
        n.append(n[-1] + (not h))
    x = {"won": bool(1 in r["own"].tolist()), "up": None, "shut": None, "open": None}
    for s in range(1, T + 1):
        if grip[s - 1] > 0:
            x["shut"] = x["shut"] or s
            if x["up"] is None and thing[s, 2] - thing[0, 2] > 0.03:
                x["up"] = s
        if grip[s - 1] < 0 and x["up"] and s > x["up"] and x["open"] is None:
            x["open"] = s
    x["fell"] = bool(x["up"]) and any(math.dist(thing[s] - hand[s], thing[x["up"]] - hand[x["up"]]) > 0.08 for s in range(x["up"] + 1, (x["open"] or T + 1)))
    x["kind"] = None if x["won"] else KIND[0] if not x["up"] else KIND[1] if x["fell"] else KIND[2] if x["open"] else KIND[3]
    x["gap"] = 1000 * math.dist(thing[x["open"] - 1, :2], dest[x["open"] - 1, :2]) if x["open"] else None
    P, Q = r["state_obj_pos"], r["state_obj_quat"]
    x["bump"] = sum(1000 * math.dist(P[0, o], P[-1, o]) >= 20 or lean(Q[0, o], Q[-1, o]) >= 30 for o in range(4) if o != i and (fixed or o != to))
    x["grab"] = hand[x["shut"] - 1, :2].tolist() if x["shut"] else None
    # 碰着目的地：手里的、机器人的，第一次各在第几个任务步；停着的时候算在下一个
    held, robot = [], []
    if not fixed:
        names = [str(b) for b in r["contact_bodies"]]
        if COLUMN[k] in names:
            held = [s + 1 for s, v in enumerate(r["contact_mask"][:, names.index(COLUMN[k])]) if v]
        body, goal = [str(b) for b in r["cap_bodies"]], NAMES[to] + "_main"
        for s, pair in zip(r["cap_contact_step"], r["cap_contact_body"]):
            u, v = body[pair[0]], body[pair[1]]
            if goal in (u, v) and (v if u == goal else u).startswith(("gripper0", "robot0")):
                robot.append(int(s) + 1)
    x["hit"] = [min((n[s] + (1 if halt[s - 1] else 0) for s in v), default=None) for v in (held, robot)]
    # 挪手的账，毫米
    x["moves"], s, shift, old = [], 1, np.zeros(2), [np.array(v) for v in OLD[k]]
    while s <= T:
        if not halt[s - 1]:
            s += 1
            continue
        a = s - 1                                                   # 停以前的那一行
        while s <= T and halt[s - 1]:
            s += 1
        b, first = s - 1, not x["moves"]
        want = (1000 * thing[0, :2] + bias[0] - old[0] if first else 1000 * dest[a, :2] + bias[1] - old[1]) - shift if way == "align" else np.zeros(2)
        got = 1000 * (hand[b, :2] - hand[a, :2])
        shift = shift + got
        near = math.dist(1000 * hand[b, :2], 1000 * hand[a, :2] + want) < 2 and math.dist(hand[b], hand[b - 1]) < 0.001
        x["moves"].append({"which": "thing" if first else "goal", "at": a, "far": not near, "want": want.tolist(), "got": got.tolist()})
    return x


def one(job):
    """一个编号：K 的每一格，J 的对照，手偏的比例。"""
    mine, theirs, k, e, plan, turn = job
    X, H, tail = {}, {}, f"i{k:02d}_ep{e:03d}.npz"
    folder = lambda a: "here" if a == "here" else "moved"
    todo = [(a, b, mm) for a, b, mm, n in plan if k in WHO[a] and e < n]
    for a in {a for a, _, _ in todo}:
        for w in ("now", "align"):
            X[f"{a}_{w}"] = look(f"{theirs}/{folder(a)}/steps/{a}_{w}_{tail}", k, w, np.zeros((2, 2)))
    _, _, p, q = JOB[k]
    for a, b, mm in todo:
        v = [mm * np.array([math.cos(turn[c]), math.sin(turn[c])]) for c in (p, q)]
        bias = [v[0] if b != "goal" else np.zeros(2), v[1] if b != "thing" else np.zeros(2)]
        c = f"{a}_{b}{mm}"
        X[c] = x = look(f"{mine}/{folder(a)}/steps/{a}_align_{b}{mm}_{tail}", k, "align", bias)
        if a == "here" and b != "goal":
            y = X["here_align"]
            H[c] = NOPE if not (x["grab"] and y["grab"]) else 1000 * float(np.dot(np.subtract(x["grab"], y["grab"]), bias[0])) / float(np.dot(bias[0], bias[0]))
    return {"k": k, "e": e, "X": X, "H": H}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mine")
    ap.add_argument("theirs")
    ap.add_argument("--starts", type=int, default=50)
    ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--scale", default="", help="缩小的假批次才用：400:20,200:10")
    a = ap.parse_args()
    if not (Path(a.mine).is_dir() and Path(a.theirs).is_dir()):
        raise SystemExit("没有这个目录")
    small = {int(x): int(y) for x, y in (v.split(":") for v in a.scale.split(",") if v)}
    plan, fifty, S = [(p, q, mm, small.get(n, n)) for p, q, mm, n in PLAN], small.get(50, 50), a.starts
    turn = np.random.default_rng(20270501).random((11, 400, 7)) * 2 * math.pi
    with Pool(12) as pool:
        R = pool.map(one, [(a.mine, a.theirs, k, e, plan, turn[k, e]) for k in FOUR for e in range(max(n for *_, n in plan))], 4)
    pick = np.random.default_rng(20270502).integers(0, S, (a.draws, 11, S))
    times = {k: np.stack([(pick[:, k] == s).sum(1) for s in range(S)], 1) for k in FOUR}      # 每次重抽，每个起点被抽到几次
    ends = lambda c: [float(v) for v in np.quantile(c, [0.025, 0.975])]
    mid, ninth = (lambda v: float(np.median(v)) if len(v) else None), (lambda v: float(np.quantile(v, 0.9)) if len(v) else None)
    size = lambda v: math.hypot(*v)
    out, exact, sums = {}, {}, {}

    # 两支的差
    def differ(name, p, q, ks, n):
        curves, parts, tally = [], [], np.zeros(5, int)
        for k in ks:
            g = [(r["e"] % S, int(r["X"][p]["won"]), int(r["X"][q]["won"])) for r in R if r["k"] == k and r["e"] < n]
            if len(g) != n:
                raise SystemExit("局数不对")
            by, many = np.zeros(S, np.int64), np.zeros(S, np.int64)
            for s, u, v in g:
                by[s] += u - v
                many[s] += 1
            if len(set(many.tolist())) != 1:
                raise SystemExit("每个起点的局数不一样多")
            sums[name, k] = times[k] @ by                           # 整数
            curves.append(sums[name, k] / n)
            up, down = sum(u > v for _, u, v in g), sum(u < v for _, u, v in g)
            parts.append(F(up - down, n))
            row, m = [n, sum(u for _, u, _ in g), sum(v for _, _, v in g), down, up], up + down
            tally += row
            lo, hi = ends(curves[-1])
            out.update({f"{name} #{k} {c}": int(v) for c, v in zip(("n", "a", "b", "lost", "won"), row)} | {f"{name} #{k} diff": float(parts[-1]), f"{name} #{k} lo": lo, f"{name} #{k} hi": hi, f"{name} #{k} p": min(1.0, sum(math.comb(m, i) for i in range(min(up, down) + 1)) * 2 / 2 ** m) if m else 1.0})
            exact[name, k] = 100 * parts[-1]
        exact[name] = 100 * sum(parts) / len(parts)
        lo, hi = ends(sum(curves) / len(curves))
        out.update({f"{name} {c}": int(v) for c, v in zip(("n", "a", "b", "lost", "won"), tally)} | {f"{name} diff": float(exact[name] / 100), f"{name} lo": lo, f"{name} hi": hi})

    def floor_(name, ks, n):
        """下界，百分点，精确分数。"""
        v = sorted(int(x) for x in sum(sums[name, k] for k in ks))
        at = F(25, 1000) * (len(v) - 1)
        i, part = at.numerator // at.denominator, at - at.numerator // at.denominator
        return ((1 - part) * v[i] + part * v[min(i + 1, len(v) - 1)]) * 100 / F(n * len(ks))
    for p, q, mm, n in plan:
        c = f"{p}_{q}{mm}"
        for say, w in (("现在", "now"), ("对准", "align")):
            differ(f"{c} − {say}", c, f"{p}_{w}", WHO[p], n)
            if p != "here":
                differ(f"{c} − {say}，前 50", c, f"{p}_{w}", WHO[p], fifty)
    differ("只偏要抓的 − 只偏目的地", "here_thing20", "here_goal20", FOUR, small.get(100, 100))
    # 七项
    size_of, good = {(p, mm): n for p, q, mm, n in plan if q == "all"}, {}
    for mm in (10, 15, 20):
        rows = [("原位，四条等权", "here", FOUR, -5)] + [(f"原位，#{k}", "here", (k,), -10) for k in FOUR] + [("挪了要抓的，三条等权", "thing", THREE, 0), ("挪了目的地，两条等权", "goal", TWO, 0)]
        each = []
        for name, p, ks, line in rows:
            low = floor_(f"{p}_all{mm} − 现在", ks, size_of[p, mm])
            each.append(low - line > 0)
            out.update({f"{mm} 毫米 {name} 下界": [low.numerator, low.denominator], f"{mm} 毫米 {name} 过没过": each[-1]})
        good[mm] = each
        out[f"{mm} 毫米全过"] = all(each)
    top = [mm for i, mm in enumerate((10, 15, 20)) if all(all(good[z]) for z in (10, 15, 20)[:i + 1])]
    out["最高实测档"] = top[-1] if top else None

    # 手偏的比例
    for p, q, mm, n in plan:
        if p != "here" or q == "goal":
            continue
        c, curves, means, tally = f"{p}_{q}{mm}", [], [], np.zeros(3, int)
        for k in FOUR:
            v = [(r["e"] % S, r["H"][c]) for r in R if r["k"] == k and r["e"] < n]
            use = [(s, x) for s, x in v if x != NOPE]
            top_, bot = np.zeros(S), np.zeros(S)
            for s, x in use:
                top_[s] += x
                bot[s] += 1
            with np.errstate(invalid="ignore", divide="ignore"):
                line = times[k] @ top_ / (times[k] @ bot)
            line = line if np.isfinite(line).all() else np.full(len(line), np.nan)
            curves.append(line)
            means.append(sum(x for _, x in use) / len(use) if use else None)
            tally += [len(v), len(use), len(v) - len(use)]
            lo, hi = ends(line) if use else (None, None)
            out.update({f"手偏 {c} #{k} all": len(v), f"手偏 {c} #{k} n": len(use), f"手偏 {c} #{k} starts": len({s for s, _ in use}), f"手偏 {c} #{k} missing": len(v) - len(use), f"手偏 {c} #{k} mean": means[-1], f"手偏 {c} #{k} lo": lo, f"手偏 {c} #{k} hi": hi})
        lo, hi = (None, None) if None in means else ends(sum(curves) / 4)
        out.update({f"手偏 {c} {x}": int(v) for x, v in zip(("all", "n", "missing"), tally)} | {f"手偏 {c} mean": None if None in means else sum(means) / 4, f"手偏 {c} lo": lo, f"手偏 {c} hi": hi})

    # 每一格每条指令，K 和 J 的同样编号
    for p, q, mm, n in plan:
        for k in WHO[p]:
            for say, w in (("看偏", f"{p}_{q}{mm}"), ("对准", f"{p}_align"), ("现在", f"{p}_now")):
                v, head = [r["X"][w] for r in R if r["k"] == k and r["e"] < n], f"{p}_{q}{mm} #{k} {say}"
                gap = [x["gap"] for x in v if x["gap"] is not None]
                out.update({f"{head} n": len(v), f"{head} won": sum(x["won"] for x in v), f"{head} bump": sum(x["bump"] > 0 for x in v), f"{head} gap": mid(gap), f"{head} gap nine": ninth(gap)} | {f"{head} kind {y}": sum(x["kind"] == y for x in v) for y in KIND})
                for which in ("thing", "goal") if say != "现在" else ():
                    z = [y for x in v for y in x["moves"] if y["which"] == which]
                    miss = [math.dist(y["want"], y["got"]) for y in z]
                    out.update({f"{head} {which} n": len(z), f"{head} {which} far": sum(y["far"] for y in z), f"{head} {which} want": mid([size(y["want"]) for y in z]), f"{head} {which} got": mid([size(y["got"]) for y in z]), f"{head} {which} miss": mid(miss), f"{head} {which} miss most": max(miss, default=None)})

    # 十三条预测
    inside = lambda v, lo, hi: v is not None and F(lo) <= F(v) <= F(hi)
    here = {mm: exact[f"here_all{mm} − 现在"] for mm in (10, 15, 20)}
    r10, drop = out["手偏 here_all10 mean"], {k: exact["here_all20 − 现在", k] for k in FOUR}
    thing, goal = exact["thing_all20 − 现在"], exact["goal_all20 − 现在"]
    p7, q7 = (F(out[f"here_all20 #7 {w} kind 没拿起来"], out[f"here_all20 #7 {w} n"]) for w in ("看偏", "对准"))
    say = {"Claude 1": all(good[10]) and inside(here[10], 0, F(9, 2)), "Claude 2": all(good[15]) and inside(here[15], -3, 3), "Claude 3": not all(good[20]) and inside(here[20], -12, -2), "Claude 4": min(drop[1], drop[9]) <= min(drop[2], drop[7]), "Claude 5": inside(thing, 36, 54) and inside(goal, 45, 64),
           "Claude 6": inside(exact["here_thing20 − 现在"], -6, 1) and inside(exact["here_goal20 − 现在"], -5, 3), "Claude 7": inside(r10, F(95, 100), F(108, 100)), "Astra 1": inside(here[10], -3, 3), "Astra 2": inside(here[15], -9, -1) and not all(good[15][:5]), "Astra 3": inside(here[20], -22, -6) and p7 > q7,
           "Astra 4": inside(thing, 25, 51) and inside(goal, 33, 61), "Astra 5": inside(exact["只偏要抓的 − 只偏目的地"], -10, 2), "Astra 6": inside(r10, F(85, 100), F(110, 100))}
    out.update({f"预测 {k}": "成立" if v else "不成立" for k, v in say.items()})
    each = {f"{w} #{r['k']} {r['e']}": [x["up"], x["shut"], x["open"], x["moves"][1]["at"] if len(x["moves"]) > 1 else None, *x["hit"], x["won"], x["kind"], x["fell"], x["bump"], len(x["moves"]), sum(y["far"] for y in x["moves"]), [v for y in x["moves"] for v in y["want"]], [v for y in x["moves"] for v in y["got"]], x["gap"], r["H"].get(w)] for r in R for w, x in r["X"].items()}
    print(json.dumps({"数": out, "逐局": each}, ensure_ascii=False))


if __name__ == "__main__":
    main()
