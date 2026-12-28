"""顺着停（L）：另写的一份重算（docs/gen2/coast.md 第 6 节第 5、7 条）。只用 numpy 和标准库，不导入 cerebel：从 L、F、K、J 原始的逐步记录重算报表里的每一个数，和报表用的程序各写各的。

    python scripts/gen2_coast_recount.py runs/gen2_coast one|both      # 打印一个 JSON：{数: {名字: 数}, 甲: {…逐局}, 甲行: {…}, 乙: {…逐局}}；gen2_coast.py verify 会叫它，并逐个比
滑了几步、在哪一步锁，只看手和朝向另推；停在哪几步只看逐步的 held；到没到位照目的地的真位置、重新生成的偏、手真的挪了多少另算；做没做成、放在哪、掉没掉都自己数。不看记录里写的 moves、coast、looks、bias、success。
"""
import argparse
import json
import math
from fractions import Fraction as F
from multiprocessing import Pool
from pathlib import Path

import numpy as np

NAMES = ["akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"]      # state_obj_pos 的次序，读的时候核
GRAB = {1: 0, 2: 2, 4: 0, 5: 0, 7: 1, 9: 0, 10: 2}                  # 有东西要抓的七条，抓第几样
TO = {1: ("site", 4, 5), 2: ("site", 0, 4), 7: ("obj", 0, 0), 9: ("obj", 3, 3)}      # 目的地在哪一列、第几个；角度表里第几列
OLD = {1: ((-89.64, -0.62), (-260.24, 210.23)), 2: ((-200.37, -49.06), (25.98, -255.14)), 7: ((-49.70, 130.59), (-85.62, 1.56)), 9: ((-90.76, -0.09), (48.57, -19.22))}      # 毫米
KIND = ["没拿起来", "中途掉了", "放偏了", "别的"]
FOUR, ALL = (1, 2, 7, 9), range(11)
A3, P3 = ("顺着", "拉回", "不停"), (("顺着", "拉回"), ("顺着", "不停"), ("拉回", "不停"))


def spin(p, q):
    """两个朝向差几度（xyzw）。"""
    p, q = np.asarray(p), np.asarray(q)
    v = p[3] * q[:3] - q[3] * p[:3] - np.cross(p[:3], q[:3]) * -1   # q·p⁻¹ 的矢量部分，符号不影响大小
    w = abs(float(p @ q))
    return math.degrees(2 * math.atan2(float(np.linalg.norm(v)), w))


def lean(q0, q1):
    def turn(q, v):
        u, s = np.array(q[:3]), q[3]
        return v + 2 * np.cross(u, np.cross(u, v) + s * v)
    now = turn(q1, turn([-q0[0], -q0[1], -q0[2], q0[3]], np.array([0.0, 0.0, 1.0])))
    return math.degrees(math.atan2(math.hypot(now[0], now[1]), now[2]))


def load(path, *more):
    with np.load(path) as z:
        m = json.loads(str(z["meta"]))
        r = {c: z[c] for c in ("action_cmd", "held", "own", "state_eef_pos", "state_eef_quat", "state_obj_pos", "state_obj_quat", "state_site_pos", *more)}
    if m["state_objects"] != NAMES or not m["state_sites"][4].startswith("flat_stove_1_cook") or not m["state_sites"][0].startswith("wooden_cabinet_1_top_side"):
        raise ValueError("次序变了")
    return m, r


def still(H, Q, i):
    j = i - 1 if i else 0
    return math.dist(H[i], H[j]) < 0.001 and spin(Q[j], Q[i]) < 0.5


def slide(H, Q, s, on):
    for n in range(21):
        if not on or n == 20 or still(H, Q, s + n):
            return n, still(H, Q, s + n)


def blocks(held):
    """停的几段 [(停以前那一行, 停完那一行)]。"""
    out, s, T = [], 0, len(held)
    while s < T:
        if held[s] > 0:
            a = s
            while s < T and held[s] > 0:
                s += 1
            out.append((a, s))
        else:
            s += 1
    return out


def next_(c, start, sign):
    return next((i for i in range(start, len(c)) if c[i] * sign > 0), None)


# ---------------------------------------------------------------- 甲
def one(job):
    root, old, k, e = job
    tail, cap = f"i{k:02d}_ep{e:03d}.npz", ("cap_bodies", "cap_contact_step", "cap_contact_body")
    R = {"顺着": load(f"{root}/one/steps/C_{tail}", *cap), "拉回": load(f"{old}/steps/C_{tail}", *cap), "不停": load(f"{old}/steps/D_{tail}", *cap)}
    t = R["拉回"][0]["t"]
    H, Q, c, O = (R["拉回"][1][x] for x in ("state_eef_pos", "state_eef_quat", "action_cmd", "state_obj_pos"))
    v = H[t] - H[t - 1]
    phase, g = "别的", GRAB.get(k)
    if g is not None:
        shut = [i for i in range(t) if c[i, 6] > 0]
        up = [i for i in shut if O[i + 1, g, 2] - O[0, g, 2] > 0.03]
        phase = "去抓" if not shut else "拿着走" if up and all(c[i, 6] >= 0 for i in range(up[0], t)) else "别的"

    def pads(r):
        b, out = [str(x) for x in r["cap_bodies"]], set()
        for s, (i, j) in zip(r["cap_contact_step"], r["cap_contact_body"]):
            if "plate_1_main" in (b[i], b[j]) and (b[i].startswith("gripper0") or b[j].startswith("gripper0")):
                out.add(int(s))
        return out
    X = {}
    for w, (_, r) in R.items():
        h, q, a, o = r["state_eef_pos"], r["state_eef_quat"], r["action_cmd"][:, 6], r["state_obj_pos"]
        T, end, x = len(a), t, {"n": None, "slow": None, "far": None, "turn": None, "plate": None, "held": None}
        if w != "不停":
            (s, end), = blocks(r["held"])
            if s != t:
                raise ValueError("停的地方不对")
            x["n"], x["slow"] = slide(h, q, t, w == "顺着")
            x["far"], x["turn"] = 1000 * max(math.dist(h[i], h[t]) for i in range(t, end + 1)), max(spin(q[t], q[i]) for i in range(t, end + 1))
            if k == 6:
                x["plate"], x["held"] = 1000 * math.dist(o[end, 3], o[t, 3]), any(t <= i < end for i in pads(r))
        shut, drop = next_(a, end, 1), next_(a, end, -1)
        x.update(won=bool((r["own"] == 1).any()), go=(h[end + 8] - h[t]).tolist() if end + 8 <= T else None, grab=h[shut].tolist() if phase == "去抓" and shut is not None else None, put=o[drop, g].tolist() if phase == "拿着走" and drop is not None else None, drop=None)
        if phase == "拿着走":
            x["drop"] = any(math.dist(o[i, g] - h[i], o[t, g] - h[t]) > 0.08 for i in range(t, (T if drop is None else drop) + 1))
        X[w] = x
    fast = math.dist(H[t], H[t - 1]) >= 0.005
    return {"k": k, "e": e, "t": t, "phase": phase, "v": v.tolist(), "fast": fast, "moving": bool(fast and X["拉回"]["go"] and X["不停"]["go"]), "still": still(H, Q, t), "touch": k == 6 and (t - 1) in pads(R["拉回"][1]), "X": X}


# ---------------------------------------------------------------- 乙
def two(job):
    root, old, now, k, e, turn = job
    sort, col, row = TO[k]
    g, X = GRAB[k], {}
    for mm in (10, 15):
        name, b = f"steps/here_align_all{mm}_i{k:02d}_ep{e:03d}.npz", {j: mm * np.array([math.cos(turn[j]), math.sin(turn[j])]) for j in (g, row)}
        for w, p, on in (("顺着", f"{root}/two/{name}", True), ("拉回", f"{old}/{name}", False)):
            X[f"{w} {mm}"] = arm(p, k, g, sort, col, b[g], b[row], on)
    X["现在"] = arm(f"{now}/steps/here_now_i{k:02d}_ep{e:03d}.npz", k, g, sort, col, None, None, False)
    return {"k": k, "e": e, "X": X}


def arm(path, k, g, sort, col, bg, bt, on):
    m, r = load(path)
    H, Q, c, O, S = (r[x] for x in ("state_eef_pos", "state_eef_quat", "action_cmd", "state_obj_pos", "state_obj_quat"))
    dest, T, grip = (r["state_site_pos"] if sort == "site" else O)[:, col], len(c), c[:, 6]
    own = r["own"].tolist()
    run = 0
    for i, y in enumerate(own):                                     # 连续 10 次成立：停的步不算、断开
        run = run + 1 if y == 1 else 0
    x = {"won": 1 in own, "ten": run >= 10, "why": "没有第二次停", "put": None, "s": None, "q": None, "r": None, "slow": None, "near": None, "slid": None, "after": None, "far": None}
    # 没做成的是哪样、碰倒
    up = next((i + 1 for i in range(T) if grip[i] > 0 and O[i + 1, g, 2] - O[0, g, 2] > 0.03), None)
    leave = None if up is None else next((i + 1 for i in range(up, T) if grip[i] < 0), None)
    fell = up is not None and any(math.dist(O[s, g] - H[s], O[up, g] - H[up]) > 0.08 for s in range(up + 1, leave or T + 1))
    x["kind"] = None if x["won"] else KIND[0] if up is None else KIND[1] if fell else KIND[2] if leave else KIND[3]
    x["bump"] = sum(1000 * math.dist(O[0, o], O[-1, o]) >= 20 or lean(S[0, o], S[-1, o]) >= 30 for o in range(4) if o != g and (sort == "site" or o != col))
    if bg is None:
        return x
    B, shift = blocks(r["held"]), np.zeros(2)
    if len(B) > 1:
        (s0, r0), (s, end) = B
        n0, _ = slide(H, Q, s0, on)
        shift = 1000 * (H[r0, :2] - H[s0 + n0, :2])
        n, slow = slide(H, Q, s, on)
        q = s + n
        want = 1000 * dest[q, :2] + bt - np.array(OLD[k][1]) - shift
        near = math.dist(1000 * H[end, :2], 1000 * H[q, :2] + want) < 2 and math.dist(H[end], H[end - 1]) < 0.001
        j = next_(grip, end, -1)
        gone = any(math.dist(O[i, g] - H[i], O[s, g] - H[s]) > 0.08 for i in range(s, (T if j is None else j) + 1))
        most = lambda a, b: 1000 * max(math.dist(H[i], H[a]) for i in range(a, b + 1))
        x.update(s=s, q=q, r=end, slow=slow, near=near, slid=most(s, q), after=most(q, end), far=most(s, end), put=None if j is None else (1000 * (O[j, g, :2] - dest[j, :2])).tolist(), why="没张过爪" if j is None else "掉过" if gone else None)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("what", choices=("one", "both"))
    for n, v in (("f", "runs/gen2_pause/bcd"), ("k", "runs/gen2_blur/here"), ("j", "runs/gen2_align/here")):
        ap.add_argument(f"--{n}", default=v)
    for n, v in (("starts", 50), ("draws", 10_000), ("n1", 100), ("n2", 400), ("moving", 735), ("pairs", 640), ("least", 45)):
        ap.add_argument(f"--{n}", type=int, default=v)
    a = ap.parse_args()
    if not Path(a.root).is_dir():
        raise SystemExit(f"没有 {a.root}")
    S, out = a.starts, {}
    turn = np.random.default_rng(20270501).random((11, 400, 7)) * 2 * math.pi
    with Pool(12) as pool:
        A = pool.map(one, [(a.root, a.f, k, e) for k in ALL for e in range(a.n1)], 4)
        B = pool.map(two, [(a.root, a.k, a.j, k, e, turn[k, e]) for k in FOUR for e in range(a.n2)], 4) if a.what == "both" else []
    pick = np.random.default_rng(20270602).integers(0, S, (a.draws, 11, S))
    many = np.stack([(pick == s).sum(2) for s in range(S)], 2)      # 每次重抽、每条指令，每个起点被抽到几次
    half = lambda v: float(np.median(v)) if len(v) else None
    most = lambda v: float(max(v)) if len(v) else None
    ends = lambda c: [float(v) for v in np.quantile(c, [0.025, 0.975])]

    def put(name, ci):
        lo, hi = ci or (None, None)
        out.update({f"{name} lo": lo, f"{name} hi": hi})

    def differ(head, cells, rows, n):
        """cells：[(名字, 指令, 前者, 后者)]，等权 → (差的精确分数, 下界的精确分数)，百分点。"""
        total, parts, curves, tally = 0, [], [], np.zeros(5, int)
        for name, k, p, q in cells:
            g = [(r["e"] % S, int(r["X"][p]["won"]), int(r["X"][q]["won"])) for r in rows if r["k"] == k]
            by, size = np.zeros(S, np.int64), np.zeros(S, np.int64)
            for s, u, v in g:
                by[s] += u - v
                size[s] += 1
            if len(g) != n or len(set(size.tolist())) != 1:
                raise SystemExit("局数不对")
            sums = many[:, k] @ by
            total = total + sums
            up, down = sum(u > v for _, u, v in g), sum(u < v for _, u, v in g)
            row, m = [n, sum(u for _, u, _ in g), sum(v for _, _, v in g), down, up], up + down
            tally += row
            parts.append(F(up - down, n))
            curves.append(sums / n)
            out.update({f"{head} each {name} {c}": int(v) for c, v in zip(("n", "a", "b", "lost", "won"), row)} | {f"{head} each {name} diff": float(parts[-1]), f"{head} each {name} p": min(1.0, sum(math.comb(m, i) for i in range(min(up, down) + 1)) * 2 / 2 ** m) if m else 1.0})
            put(f"{head} each {name}", ends(curves[-1]))
        v, at = sorted(int(x) for x in total), F(25, 1000) * (len(total) - 1)
        i, part = at.numerator // at.denominator, at - at.numerator // at.denominator
        low, diff = ((1 - part) * v[i] + part * v[min(i + 1, len(v) - 1)]) * 100 / F(n * len(cells)), sum(parts) / len(parts)
        out.update({f"{head} {c}": int(v) for c, v in zip(("n", "a", "b", "lost", "won"), tally)} | {f"{head} diff": float(diff), f"{head} low": [low.numerator, low.denominator]})
        put(head, ends(sum(curves) / len(curves)))
        return 100 * diff, low

    def median(head, items):
        """[(指令, 起点, 数)] 的中位和区间：每次重抽，把抽到的都摊开，排序取中间。"""
        out.update({f"{head} n": len(items), f"{head} starts": len({(k, s) for k, s, _ in items}), f"{head} mid": half([v for *_, v in items])})
        if not items:
            return put(head, None)
        items = sorted(items, key=lambda z: z[2])
        v, w = np.array([z[2] for z in items]), many[:, [z[0] for z in items], [z[1] for z in items]]
        c = np.cumsum(w, 1)
        n = c[:, -1]
        if (n == 0).any():
            return put(head, None)
        low, high = (v[(c > j[:, None]).argmax(1)] for j in ((n - 1) // 2, n // 2))      # 从 0 数的第 j 个
        ci = ends((low + high) / 2)
        put(head, ci)
        return ci

    # ================================================================ 甲
    move = [r for r in A if r["moving"]]
    lack = [r for r in move if not r["X"]["顺着"]["go"]]
    dot, sub = (lambda u, v: sum(x * y for x, y in zip(u, v))), (lambda u, v: [x - y for x, y in zip(u, v)])
    top, low = np.zeros((11, S)), np.zeros((11, S))
    for r in move if not lack else ():
        x = r["X"]
        top[r["k"], r["e"] % S] += dot(r["v"], sub(x["顺着"]["go"], x["拉回"]["go"]))
        low[r["k"], r["e"] % S] += dot(r["v"], sub(x["不停"]["go"], x["拉回"]["go"]))
    up, down = (np.einsum("dks,ks->d", many.astype(float), z) for z in (top, low))
    bad = int((down <= 0).sum())
    ratio, ci = float(top.sum() / low.sum()), None if bad else ends(up / down)
    out.update({"甲 back n": len(move), "甲 back ratio": ratio, "甲 back bad": bad})
    put("甲 back", ci)
    D = {}
    for p, q in P3:
        D[p, q] = differ(f"甲 pairs {p} − {q}", [(f"#{k}", k, p, q) for k in ALL], A, a.n1)
    good = {"甲一": not lack and len(move) == a.moving and ci is not None and ci[0] > 0.5 and ci[1] < 1.5, "甲二": D["顺着", "拉回"][1] > F(-5, 2)}
    out.update({f"甲 ok {k}": bool(v) for k, v in good.items()} | {"甲 passed": all(good.values())})
    for ph in ("去抓", "拿着走", "别的"):
        g = [r for r in A if r["phase"] == ph]
        out.update({f"甲 arms 阶段 {ph} n": len(g)} | {f"甲 arms 阶段 {ph} {w}": sum(r["X"][w]["won"] for r in g) for w in A3})
    for name, g in (("全部", A), ("在走的", move)):
        for w in A3[:2]:
            x, h = [r["X"][w] for r in g], f"甲 arms 滑 {name} {w}"
            out.update({f"{h} n": len(x), f"{h} over 40": sum(y["far"] > 40 for y in x), f"{h} full": sum(y["n"] == 20 for y in x), f"{h} not slow": sum(y["n"] == 20 and not y["slow"] for y in x)} | {f"{h} {c}{z}": f([y[i] for y in x]) for c, i in (("steps", "n"), ("far", "far"), ("turn", "turn")) for z, f in (("", half), (" most", most))})
    for name, ph, key in (("放手差", "拿着走", "put"), ("合爪差", "去抓", "grab")):
        for p, q in P3:
            items = []
            for r in A:
                x, y, v = r["X"][p][key], r["X"][q][key], r["v"]
                s = 1000 * math.hypot(v[0], v[1])
                if r["phase"] == ph and s >= 3 and x and y:
                    items.append((r["k"], r["e"] % S, 1000 * ((x[0] - y[0]) * v[0] + (x[1] - y[1]) * v[1]) / math.hypot(v[0], v[1])))
            median(f"甲 mids {name} {p} − {q}", items)
            if ph == "拿着走":
                median(f"甲 mids {name} {p} − {q}，碗放盘子", [z for z in items if z[0] == 9])
    g, h = [r for r in A if r["k"] == 6], "甲 arms 推盘子"
    out.update({f"{h} n": len(g), f"{h} touch": sum(r["touch"] for r in g)} | {f"{h} {w}": sum(r["X"][w]["won"] for r in g) for w in A3} | {f"{h} {w} 碰着的": sum(r["X"][w]["won"] for r in g if r["touch"]) for w in A3} | {f"{h} {w} 盘子{z}": f([r["X"][w]["plate"] for r in g]) for w in A3[:2] for z, f in (("", half), ("最多", most))} | {f"{h} {w} 停着碰过": sum(r["X"][w]["held"] for r in g) for w in A3[:2]})
    g = [r for r in A if r["phase"] == "拿着走"]
    out.update({"甲 arms 掉了 n": len(g)} | {f"甲 arms 掉了 {w}": sum(r["X"][w]["drop"] for r in g) for w in A3})
    out.update({"甲 arms 筛掉的 n": len(A), "甲 arms 筛掉的 用上的": len(move), "甲 arms 筛掉的 走不到 5 毫米": sum(not r["fast"] for r in A), "甲 arms 筛掉的 不够 8 步": sum(r["fast"] and not r["moving"] for r in A)})

    # ================================================================ 乙
    E = {}
    if B:
        for k in FOUR:
            for tail, mms in (("", (10, 15)), (" 10 毫米", (10,)), (" 15 毫米", (15,))):
                h, both, lost = f"乙 places #{k}{tail}", [], {w: {y: 0 for y in ("没有第二次停", "没张过爪", "掉过")} for w in A3[:2]}
                single, neither = dict.fromkeys(A3[:2], 0), 0
                rows = [r for r in B if r["k"] == k]
                for r in rows:
                    for mm in mms:
                        x, y = r["X"][f"顺着 {mm}"], r["X"][f"拉回 {mm}"]
                        for w, z, o in (("顺着", x, y), ("拉回", y, x)):
                            if z["why"]:
                                lost[w][z["why"]] += 1
                                single[w] += o["why"] is None
                        neither += bool(x["why"] and y["why"])
                        if not x["why"] and not y["why"]:
                            both.append((k, r["e"] % S, x["put"], y["put"]))
                out.update({f"{h} asked": len(rows) * len(mms), f"{h} n": len(both), f"{h} starts": len({s for _, s, *_ in both}), f"{h} lack both": neither} | {f"{h} lack {w} {y}": n for w, v in lost.items() for y, n in v.items()} | {f"{h} lack only {w}": n for w, n in single.items()})
                for c, f in (("x", lambda u, v: u[0] - v[0]), ("y", lambda u, v: u[1] - v[1]), ("far", lambda u, v: math.hypot(*u) - math.hypot(*v)), ("apart", math.dist)):
                    E[k, tail, c] = median(f"{h} {c}", [(k, s, f(u, v)) for _, s, u, v in both])
                for i, w in ((2, "顺着"), (3, "拉回")):
                    out.update({f"{h} {w} x": half([z[i][0] for z in both]), f"{h} {w} y": half([z[i][1] for z in both]), f"{h} {w} far": half([math.hypot(*z[i]) for z in both])})
        both = differ("乙 pairs 两档合着 − 拉回", [(f"{mm} 毫米 #{k}", k, f"顺着 {mm}", f"拉回 {mm}") for mm in (10, 15) for k in FOUR], B, a.n2)
        five = {}
        for mm in (10, 15):
            differ(f"乙 pairs {mm} 毫米 − 拉回", [(f"#{k}", k, f"顺着 {mm}", f"拉回 {mm}") for k in FOUR], B, a.n2)
            five[mm] = [differ(f"乙 pairs {mm} 毫米 − 现在", [(f"#{k}", k, f"顺着 {mm}", "现在") for k in FOUR], B, a.n2)[1]]
            keep = dict(out)
            five[mm] += [differ("临时", [(f"#{k}", k, f"顺着 {mm}", "现在")], B, a.n2)[1] for k in FOUR]
            out.clear()
            out.update(keep)
            for name, v, line in zip(("四条等权", *(f"#{k}" for k in FOUR)), five[mm], (-5, *(-10,) * 4)):
                out.update({f"乙 five {mm} 毫米，{name} low": [v.numerator, v.denominator], f"乙 five {mm} 毫米，{name} line": line, f"乙 five {mm} 毫米，{name} ok": v > line})
        able, xs = out["乙 places #9 n"] >= a.pairs and out["乙 places #9 starts"] >= a.least, E[9, "", "x"]
        good |= {"乙一": bool(able and xs is not None and xs[0] > 8.5 and xs[1] < 25.5), "乙二": both[1] > 0}
        out.update({"乙 able": bool(able), "乙 ok 乙一": good["乙一"], "乙 ok 乙二": good["乙二"], "乙 passed": good["乙一"] and good["乙二"]})
        for mm in (10, 15):
            for k in FOUR:
                rows = [r["X"] for r in B if r["k"] == k]
                for w, key in (("顺着", f"顺着 {mm}"), ("拉回", f"拉回 {mm}"), ("现在", "现在")):
                    y, h = [r[key] for r in rows], f"乙 arms {mm} 毫米 #{k} {w}"
                    out.update({f"{h} n": len(y), f"{h} won": sum(z["won"] for z in y), f"{h} ten": sum(z["ten"] for z in y), f"{h} bump": sum(z["bump"] > 0 for z in y)} | {f"{h} kind {c}": sum(z["kind"] == c for z in y) for c in KIND})
                    if w == "现在":
                        continue
                    y, h = [z for z in y if z["s"] is not None], f"乙 arms 停 {mm} 毫米 #{k} {w}"
                    out.update({f"{h} n": len(y), f"{h} full": sum(z["q"] - z["s"] == 20 for z in y), f"{h} not slow": sum(z["q"] - z["s"] == 20 and not z["slow"] for z in y), f"{h} short": sum(not z["near"] for z in y), f"{h} glide": half([z["q"] - z["s"] for z in y]), f"{h} glide most": most([z["q"] - z["s"] for z in y]), f"{h} locked": half([z["r"] - z["q"] for z in y]), f"{h} held": half([z["r"] - z["s"] for z in y])} | {f"{h} {c}{t}": f([z[c] for z in y]) for c in ("slid", "after", "far") for t, f in (("", half), (" most", most))})
                more = [(r[f"顺着 {mm}"], r[f"拉回 {mm}"]) for r in rows if r[f"顺着 {mm}"]["s"] is not None and r[f"拉回 {mm}"]["s"] is not None]
                out.update({f"乙 arms 停 {mm} 毫米 #{k} 多停 n": len(more), f"乙 arms 停 {mm} 毫米 #{k} 多停 more": half([(u["r"] - u["s"]) - (v["r"] - v["s"]) for u, v in more])})

    # ================================================================ 预测
    inside, h = (lambda v, lo, hi: v is not None and F(lo) <= F(v) <= F(hi)), "甲 arms 滑 在走的 顺着"
    far, far_most, steps = out[f"{h} far"], out[f"{h} far most"], out[f"{h} steps"]
    pull, free = D["顺着", "拉回"][0], D["顺着", "不停"][0]
    say = {"Claude 1": good["甲一"] and inside(ratio, F(7, 10), 1), "Claude 2": good["甲二"] and inside(pull, 0, 3), "Claude 3": inside(free, F(-3, 2), 1), "Claude 4": inside(far, 10, 16) and inside(far_most, 25, 50) and inside(steps, 4, 8), "Claude 5": None, "Claude 6": None, "Claude 7": None,
           "Astra 1": inside(ratio, F(11, 20), F(9, 10)), "Astra 2": inside(pull, -1, F(5, 2)), "Astra 3": inside(free, F(-16, 5), F(1, 2)), "Astra 4": inside(far, 10, 17) and far_most > 25, "Astra 5": None, "Astra 6": None, "Astra 7": None}
    if B:
        x = out["乙 places #9 x mid"]
        say |= {"Claude 5": good["乙一"] and inside(x, 11, 17), "Claude 6": good["乙二"] and inside(both[0], F(4, 5), F(7, 2)), "Claude 7": five[15][0] <= -5, "Astra 5": inside(x, 7, 17), "Astra 6": inside(both[0], 0, 3), "Astra 7": not (five[15][0] > -5 and all(v > -10 for v in five[15][1:]))}
    out.update({f"预测 {k}": "未判" if v is None else "成立" if v else "不成立" for k, v in say.items()})
    each1 = {f"{w} #{r['k']} {r['e']}": [x["won"], x["go"], x["grab"], x["put"], x["drop"], x["n"], x["slow"], x["far"], x["turn"], x["plate"], x["held"]] for r in A for w, x in r["X"].items()}
    line1 = {f"#{r['k']} {r['e']}": [r["t"], r["phase"], r["v"], r["moving"], r["still"], r["touch"]] for r in A}
    each2 = {f"{w} #{r['k']} {r['e']}": [x[c] for c in ("won", "ten", "kind", "bump", "why", "put", "s", "q", "r", "slow", "near", "slid", "after", "far")] for r in B for w, x in r["X"].items()}
    print(json.dumps({"数": out, "甲": each1, "甲行": line1, "乙": each2}, ensure_ascii=False))


if __name__ == "__main__":
    main()
