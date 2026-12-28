"""对准（J）：另写的一份重算（docs/gen2/align.md 第 6 节第 6、8 条）。只用 numpy 和标准库，不导入 cerebel：从原始的逐步记录重算报表里第 5 节的每一个数，和报表用的程序各写各的。

    python scripts/gen2_align_recount.py runs/gen2_align      # 打印一个 JSON：{数: {名字: 数}, 逐局: {支 #几 编号: 几个步号}, 逐对: {…: 共同步}}；gen2_align.py verify 会叫它，并逐个比
逐局 = 拿起来、第一次张爪、第二次挪以前走了几步（环境步），手里的、机器人的第一次碰到目的地（任务步）；逐对 = [共同步或者用不了的原因, 谁先, 哪件先]，只有挪目的地的有。
停在哪几步只看逐步的 held 那一列，挪手的账、做没做成、碰没碰到都自己数，不看记录里写的 moves、first、success。共同步的四件事一件一件数，两局对调再算一遍，不同就报错。
"""
import argparse
import json
import math
from fractions import Fraction as F
from multiprocessing import Pool
from pathlib import Path

import numpy as np

BOWL, CHEESE, BOTTLE, PLATE = range(4)                              # state_obj_pos 的次序，读的时候核
NAMES = ["akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"]
WHAT = {1: (BOWL, ("site", 4)), 2: (BOTTLE, ("site", 0)), 7: (CHEESE, ("obj", BOWL)), 9: (BOWL, ("obj", PLATE))}
OLD = {1: ((-89.64, -0.62), (-260.24, 210.23)), 2: ((-200.37, -49.06), (25.98, -255.14)), 7: ((-49.70, 130.59), (-85.62, 1.56)), 9: ((-90.76, -0.09), (48.57, -19.22))}      # 毫米
COLUMN = {7: "cream_cheese_1_main", 9: "plate_1_main"}              # contact_mask 以碗为一边：#7 看奶酪，#9 看盘子
KIND = ["没拿起来", "中途掉了", "放偏了", "别的"]
LAYOUT = [("here", "now"), ("here", "stop"), ("here", "align"), ("thing", "now"), ("thing", "align"), ("goal", "now"), ("goal", "align")]


def planned(k, e, many, few):
    """这个编号该有哪几支。"""
    out = []
    for a, w in LAYOUT:
        if a == "thing" and k == 9 or a == "goal" and k not in (7, 9):
            continue
        if e < (many if a == "here" and w != "stop" or (a, w, k) == ("goal", "now", 7) else few):
            out.append((a, w))
    return out


def lean(q0, q1):
    """把起始时的竖直方向刻在东西上，后来它和竖直差几度。"""
    def turn(q, v):
        u, s = np.array(q[:3]), q[3]
        return v + 2 * np.cross(u, np.cross(u, v) + s * v)
    z = np.array([0.0, 0.0, 1.0])
    back = turn([-q0[0], -q0[1], -q0[2], q0[3]], z)
    now = turn(q1, back)
    return math.degrees(math.atan2(math.hypot(now[0], now[1]), now[2]))


def look(p):
    """一个文件 → 要用的数和几条轨迹。挪不成的 → None。"""
    with np.load(p) as z:
        m = json.loads(str(z["meta"]))
        if m.get("nowhere"):
            return None
        r = {c: z[c] for c in z.files if c in ("action_cmd", "held", "own", "contact_mask", "contact_bodies", "cap_bodies", "cap_contact_step", "cap_contact_body") or c.startswith("state_")}
    if m["state_objects"] != NAMES or m["state_sites"][4] != "flat_stove_1_cook_region" or m["state_sites"][0] != "wooden_cabinet_1_top_side":
        raise SystemExit(f"{p} 的次序变了")
    k = m["instr"]
    i, (sort, j) = WHAT[k]
    hand, thing, T = r["state_eef_pos"], r["state_obj_pos"][:, i], len(r["held"])
    dest = (r["state_site_pos"] if sort == "site" else r["state_obj_pos"])[:, j]
    grip, halt = r["action_cmd"][:, 6], r["held"] > 0
    n, count = [0], 0                                               # n[s]：第 s 步做完时走过几个任务步
    for h in halt:
        count += not h
        n.append(count)
    x = {"k": k, "hand": hand[:, :2], "thing": thing[:, :2], "dest": dest[:, :2], "T": T, "n": n, "won": bool(1 in r["own"].tolist())}
    x["start"] = {"thing": thing[0, :2], "goal": dest[0, :2]}
    x["shut"] = x["up"] = x["open"] = None
    for s in range(1, T + 1):
        if grip[s - 1] > 0:
            x["shut"] = x["shut"] or s
            if x["up"] is None and thing[s, 2] - thing[0, 2] > 0.03:
                x["up"] = s
        if grip[s - 1] < 0 and x["up"] and s > x["up"] and x["open"] is None:
            x["open"] = s
    x["fell"] = False
    if x["up"]:
        base = thing[x["up"]] - hand[x["up"]]
        x["fell"] = any(math.dist(thing[s] - hand[s], base) > 0.08 for s in range(x["up"] + 1, (x["open"] or T + 1)))
    x["kind"] = None if x["won"] else KIND[0] if not x["up"] else KIND[1] if x["fell"] else KIND[2] if x["open"] else KIND[3]
    x["gap"] = 1000 * math.dist(thing[x["open"] - 1, :2], dest[x["open"] - 1, :2]) if x["open"] else None
    rest = [o for o in range(4) if o != i and not (sort == "obj" and o == j)]
    P, Q = r["state_obj_pos"], r["state_obj_quat"]
    x["bump"] = any(1000 * math.dist(P[0, o], P[-1, o]) >= 20 or lean(Q[0, o], Q[-1, o]) >= 30 for o in rest)
    x["pushed"] = 1000 * math.dist(P[0, j], P[-1, j]) if sort == "obj" else None
    # 碰着目的地：手里的、机器人的，第一次各在第几步；停着的时候算在下一个任务步
    x["hit"], x["still"] = {"手里的碰": None, "机器人碰": None}, False
    if sort == "obj":
        when = {"手里的碰": [], "机器人碰": []}
        names = [str(b) for b in r["contact_bodies"]]
        if COLUMN[k] in names:
            when["手里的碰"] = [s + 1 for s, v in enumerate(r["contact_mask"][:, names.index(COLUMN[k])]) if v]
        body, goal = [str(b) for b in r["cap_bodies"]], NAMES[j] + "_main"
        for s, pair in zip(r["cap_contact_step"], r["cap_contact_body"]):
            u, v = body[pair[0]], body[pair[1]]
            if goal in (u, v) and (v if u == goal else u).startswith(("gripper0", "robot0")):
                when["机器人碰"].append(int(s) + 1)
        for w, v in when.items():
            if v:
                x["hit"][w] = min(n[s] + (1 if halt[s - 1] else 0) for s in v)
                x["still"] = x["still"] or any(halt[s - 1] for s in v)
    # 挪手的账
    x["moves"], s, shift = [], 1, np.zeros(2)
    old = [np.array(v) / 1000 for v in OLD[k]]
    while s <= T:
        if not halt[s - 1]:
            s += 1
            continue
        a = s - 1                                                   # 停以前的那一行
        while s <= T and halt[s - 1]:
            s += 1
        b = s - 1
        which = "thing" if not x["moves"] else "goal"
        want = (thing[0, :2] - old[0] if which == "thing" else dest[a, :2] - old[1]) - shift if m["way"] == "align" else np.zeros(2)
        got = hand[b, :2] - hand[a, :2]
        shift = shift + got if m["way"] == "align" else shift
        near = math.dist(hand[b, :2], hand[a, :2] + want) < 0.002 and math.dist(hand[b], hand[b - 1]) < 0.001
        x["moves"].append({"which": which, "at": a, "held": b - a, "far": not near, "want": 1000 * math.hypot(*want), "got": 1000 * math.hypot(*got), "miss": 1000 * math.hypot(*(got - want))})
    return x


def shared(x, y):
    """共同步 → (第几个任务步或原因, 哪一局先, 哪件先)。"""
    if not (x["up"] and y["up"]):
        return "有一局没提起来", None, None
    if not (x["open"] and y["open"]):
        return "有一局没张过爪", None, None
    list_ = [(v["n"][v["open"]], who, "张爪") for who, v in (("a", x), ("b", y))] + [(t, who, w) for who, v in (("a", x), ("b", y)) for w, t in v["hit"].items() if t is not None]
    first = min(t for t, _, _ in list_)
    if first - 1 < max(x["n"][x["up"]], y["n"][y["up"]]):
        return "共同步早于提起来", None, None
    mine = [(who, w) for t, who, w in list_ if t == first]
    return first - 1, "".join(sorted({who for who, _ in mine})), next(w for w in ("机器人碰", "手里的碰", "张爪") if w in {w for _, w in mine})


def pair(x, y, a, w):
    """挪了的 x 对原位的 y。"""
    d = x["start"][a] - y["start"][a]
    G = lambda u, v: float(((u - v) * d).sum() / (d * d).sum())
    row = lambda r, t: 0 if t == 0 else r["n"].index(t)             # 第 t 个任务步做完的那一行
    out = {"sector": round(math.degrees(math.atan2(d[1], d[0])) / 45) % 8}
    if a == "thing":
        out["close"] = G(x["hand"][x["shut"] - 1], y["hand"][y["shut"] - 1]) if x["shut"] and y["shut"] else "有一局没合过爪"
        return out
    t, who, what = shared(x, y)
    s, back, same = shared(y, x)
    if (t, what) != (s, same) or (who, back) not in ((None, None), ("ab", "ab"), ("a", "b"), ("b", "a")):
        raise SystemExit("两局对调，共同步变了")
    out["common"] = t if isinstance(t, str) else G(x["hand"][row(x, t)], y["hand"][row(y, t)])
    out.update(t=t, who={"ab": "同时", "a": "挪了的", "b": "原位的", None: None}[who], what=what)
    why = "有一局没提起来" if not (x["up"] and y["up"]) else "有一局没张过爪" if not (x["open"] and y["open"]) else None
    for name, v in (("hand", "hand"), ("thing", "thing")):
        out[name] = why or G(x[v][x["open"] - 1], y[v][y["open"] - 1])
    out["land"] = why or G(x["thing"][x["T"]], y["thing"][y["T"]])
    if w == "now":
        t = y["up"] and y["up"] + 8
        out["eighth"] = "有一局没提起来" if not t else "没走到那一步" if t > min(x["T"], y["T"]) else G(x["hand"][t], y["hand"][t])
        out["touched"] = not isinstance(out["eighth"], str) and any(v is not None and v <= t for r in (x, y) for v in r["hit"].values())
    return out


def one(job):
    root, k, e, many, few = job
    X = {}
    for a, w in planned(k, e, many, few):
        X[a, w] = look(f"{root}/{'here' if a == 'here' else 'moved'}/steps/{a}_{w}_i{k:02d}_ep{e:03d}.npz")
    P = {(a, w): pair(X[a, w], X["here", w], a, w) for a, w in X if a != "here" and X[a, w]}
    keep = ("won", "kind", "fell", "gap", "bump", "pushed", "still", "moves", "up", "open", "hit")
    return {"k": k, "e": e, "X": {q: v and {c: v[c] for c in keep} for q, v in X.items()}, "P": P}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    for k, v in (("many", 400), ("few", 200), ("starts", 50), ("draws", 10_000), ("pairs", 50), ("spread", 25)):
        ap.add_argument(f"--{k}", type=int, default=v)
    a = ap.parse_args()
    if not Path(a.root).is_dir():
        raise SystemExit(f"没有 {a.root}")
    S = a.starts
    with Pool(12) as pool:
        R = pool.map(one, [(a.root, k, e, a.many, a.few) for k in (1, 2, 7, 9) for e in range(a.many)], 4)
    pick, out = np.random.default_rng(20270402).integers(0, S, (a.draws, 11, S)), {}
    times = {k: np.stack([(pick[:, k] == s).sum(1) for s in range(S)], 1) for k in (1, 2, 7, 9)}      # 每次重抽，每个起点被抽到几次

    def curve(k, starts, values):
        """重抽的平均：每个起点被抽到几次 × 它的和，除以 × 它的个数。"""
        top, bot = np.zeros(S), np.zeros(S)
        for s, v in zip(starts, values):
            top[s] += v
            bot[s] += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            c = times[k] @ top / (times[k] @ bot)
        return c if np.isfinite(c).all() else np.full(a.draws, np.nan)
    ends = lambda c: [float(v) for v in np.quantile(c, [0.025, 0.975])]
    mid, ninth = (lambda v: float(np.median(v)) if len(v) else None), (lambda v: float(np.quantile(v, 0.9)) if len(v) else None)

    # 成功率的差
    exact, low = {}, {}
    H, three, two, four = ("here", "now"), (1, 2, 7), (7, 9), (1, 2, 7, 9)
    for name, p, q, ks, most in (("1a", ("thing", "align"), H, three, a.few), ("1b", ("thing", "align"), ("thing", "now"), three, a.few), ("2a", ("goal", "align"), H, two, a.few), ("2b", ("goal", "align"), ("goal", "now"), two, a.few), ("3", ("here", "align"), H, four, a.many),
                                 ("停的代价", ("here", "stop"), H, four, a.few), ("停之外", ("here", "align"), ("here", "stop"), four, a.few), ("挪要抓的掉多少", ("thing", "now"), H, three, a.few), ("挪目的地掉多少", ("goal", "now"), H, two, a.few)):
        curves, parts, tally = [], [], np.zeros(5, int)
        for k in ks:
            g = [(r["e"] % S, r["X"][p]["won"], r["X"][q]["won"]) for r in R if r["k"] == k and r["e"] < most and r["X"].get(p) and r["X"].get(q)]
            up, down = sum(u and not v for _, u, v in g), sum(v and not u for _, u, v in g)
            curves.append(curve(k, [s for s, _, _ in g], [int(u) - int(v) for _, u, v in g]))
            parts.append(F(up - down, len(g)))
            row = [len(g), sum(u for _, u, _ in g), sum(v for _, _, v in g), down, up]
            tally += row
            lo, hi = ends(curves[-1])
            m = up + down
            out.update({f"{name} #{k} {c}": int(v) for c, v in zip(("n", "a", "b", "lost", "won"), row)} | {f"{name} #{k} diff": float(parts[-1]), f"{name} #{k} lo": lo, f"{name} #{k} hi": hi, f"{name} #{k} p": min(1.0, sum(math.comb(m, i) for i in range(min(up, down) + 1)) * 2 / 2 ** m) if m else 1.0})
            exact[name, k] = 100 * parts[-1]
        exact[name] = 100 * sum(parts) / len(parts)
        lo, hi = ends(sum(curves) / len(curves))
        low[name] = 100 * lo
        out.update({f"{name} {c}": int(v) for c, v in zip(("n", "a", "b", "lost", "won"), tally)} | {f"{name} diff": float(exact[name] / 100), f"{name} lo": lo, f"{name} hi": hi})
    half = {"1a": low["1a"] > -10, "1b": low["1b"] > 0, "2a": low["2a"] > -10, "2b": low["2b"] > 0, "3": low["3"] > -5}
    ok = [half["1a"] and half["1b"], half["2a"] and half["2b"], half["3"]]
    out.update({f"半条 {k}": bool(v) for k, v in half.items()} | {f"第 {i + 1} 条": bool(v) for i, v in enumerate(ok)} | {"过没过": bool(all(ok))})

    # 几个 G
    read = {}
    for a_, ks, what in (("thing", three, ("close",)), ("goal", two, ("common", "hand", "thing", "land", "eighth"))):
        for k in ks:
            for w in ("now", "align"):
                for y in what:
                    if y == "eighth" and w == "align":
                        continue
                    v = [(r["e"] % S, r["P"][a_, w][y]) for r in R if r["k"] == k and (a_, w) in r["P"]]
                    use, n = [(s, x) for s, x in v if not isinstance(x, str)], f"G #{k} {a_}_{w} {y}"
                    lo, hi = ends(curve(k, *zip(*use))) if use else (None, None)
                    out.update({f"{n} all": len(v), f"{n} n": len(use), f"{n} starts": len({s for s, _ in use}), f"{n} mean": sum(x for _, x in use) / len(use) if use else None, f"{n} lo": lo, f"{n} hi": hi})
                    for _, x in v:
                        if isinstance(x, str):
                            out[f"{n} {x}"] = out.get(f"{n} {x}", 0) + 1
                    if y == "common" and w == "now":
                        few = len(use) < a.pairs or len({s for s, _ in use}) < a.spread or not math.isfinite(lo)
                        read[k] = "不到 50 对或者 25 个起点，不判" if few else ("正向跟随弱；反着走" if hi < 0 else "正向跟随弱") if hi < 0.2 else "正向跟随强" if lo > 0.3 else "说不清"
    out.update({f"读 #{k}": v for k, v in read.items()})
    for k in two:
        g = [r["P"]["goal", "now"] for r in R if r["k"] == k and ("goal", "now") in r["P"]]
        use = [x for x in g if not isinstance(x["common"], str)]
        for x in use:
            for y in ("who", "what"):
                out[f"共同步 #{k} {x[y]}"] = out.get(f"共同步 #{k} {x[y]}", 0) + 1
        out.update({f"共同步 #{k} {n} {i}": sum(x["sector"] == i for x in v) for n, v in (("sector", use), ("every sector", g)) for i in range(8)} | {f"共同步 #{k} 第 8 步碰过": sum(x["touched"] for x in g)})

    # 每一支
    for q in LAYOUT:
        for k in four:
            mine = [r for r in R if r["k"] == k and q in r["X"]]
            if not mine:
                continue
            v, n = [r["X"][q] for r in mine if r["X"][q]], f"{q[0]}_{q[1]} #{k}"
            gap, far = [x["gap"] for x in v if x["gap"] is not None], [x["pushed"] for x in v if x["pushed"] is not None]
            out.update({f"{n} asked": len(mine), f"{n} n": len(v), f"{n} won": sum(x["won"] for x in v), f"{n} lost ids": len(mine) - len(v), f"{n} fell": sum(x["fell"] for x in v), f"{n} gap": mid(gap), f"{n} gap nine": ninth(gap), f"{n} bump": sum(x["bump"] for x in v), f"{n} still hit": sum(x["still"] for x in v), f"{n} pushed": mid(far), f"{n} pushed far": sum(x >= 20 for x in far),
                        f"{n} first few": sum(r["X"][q]["won"] for r in mine if r["e"] < a.few and r["X"][q])} | {f"{n} kind {y}": sum(x["kind"] == y for x in v) for y in KIND})
            for which in ("thing", "goal") if q[1] != "now" else ():
                z = [y for x in v for y in x["moves"] if y["which"] == which]
                out.update({f"{n} {which} n": len(z), f"{n} {which} far": sum(y["far"] for y in z), **{f"{n} {which} {c}": mid([y[c] for y in z]) for c in ("held", "want", "got", "miss")}, f"{n} {which} miss nine": ninth([y["miss"] for y in z]), f"{n} {which} miss most": max((y["miss"] for y in z), default=None)})
            if q[0] != "here":
                g = [(r["X"][q]["won"], r["X"][H]["won"]) for r in mine if r["e"] < a.few and r["X"][q] and r["X"][H]]
                out.update({f"照 E1 {n} 也做成": sum(x and y for x, y in g), f"照 E1 {n} 原来做成": sum(y for _, y in g)})

    # 十三条预测
    inside = lambda v, lo, hi: F(lo) <= F(v) <= F(hi)
    g7, g9 = out["G #7 goal_now common mean"], out["G #9 goal_now common mean"]
    rel = [out[f"G #{k} goal_align hand mean"] for k in two]
    rel = None if None in rel else (F(rel[0]) + F(rel[1])) / 2
    nine = F(100 * out["goal_now #9 won"], out["goal_now #9 n"])
    say = {"Claude 1": ok[0] and inside(exact["1a"], -8, 3), "Claude 2": ok[1] and inside(exact["2a"], -9, 3), "Claude 3": ok[2] and inside(exact["3"], F(-5, 2), 4), "Claude 4": "不够判" if any(v.startswith("不到") for v in read.values()) else inside(g7, F(-1, 10), F(3, 20)) and inside(g9, 0, F(3, 10)), "Claude 5": nine <= 25, "Claude 6": "算不了" if rel is None else inside(rel, F(85, 100), F(110, 100)),
           "Claude 7": inside(exact["1b"], 42, 64) and inside(exact["2b"], 35, 68), "Astra 1": inside(exact["1a"], -16, -3), "Astra 2": inside(exact["2a"], -12, 1), "Astra 3": inside(exact["3"], -6, 1), "Astra 4": nine < 40, "Astra 5": "算不了" if rel is None else inside(rel, F(70, 100), F(112, 100)), "Astra 6": exact["2b", 9] >= 25}
    out.update({f"预测 {k}": v if isinstance(v, str) else "成立" if v else "不成立" for k, v in say.items()})
    at = lambda q, r: f"{q[0]}_{q[1]} #{r['k']} {r['e']}"
    each = {at(q, r): [x["up"], x["open"], x["moves"][1]["at"] if len(x["moves"]) > 1 else None, x["hit"]["手里的碰"], x["hit"]["机器人碰"]] for r in R for q, x in r["X"].items() if x}
    both = {at(q, r): [x["t"], x["who"], x["what"]] for r in R for q, x in r["P"].items() if q[0] == "goal"}
    print(json.dumps({"数": out, "逐局": each, "逐对": both}, ensure_ascii=False))


if __name__ == "__main__":
    main()
