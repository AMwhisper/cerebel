"""接回去（M）：另写的一份重算（docs/gen2/rejoin.md 第 6 节第 6、7 条）。只用 numpy 和标准库，不导入 cerebel：从 M、L、F 原始的逐步记录重算报表里的每一个数，和报表用的程序各写各的。

    python scripts/gen2_rejoin_recount.py runs/gen2_rejoin      # 打印一个 JSON：{数: {名字: 数}, 支: {…逐局逐支}, 行: {…逐局}}；gen2_rejoin.py verify 会叫它，并逐个比
停在哪几步只看逐步的 held，停点就是拉回那支第一个停着的步；做没做成、为什么结束、那件事在哪一步、掉没掉都自己数。不看记录里写的 t、first、success、finish、coast、feeds，也不看登记的编号。
没有那件事、掉过的，算下端点当负无穷，算上端点当正无穷；无穷写成"正无穷""负无穷"，不许有 NaN。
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
M, L, C, D, A = "接回去", "顺着", "拉回", "不停", "没停过"
SIDE, FOUR, KS = (M, L, C, A), (M, L, C, D), range(11)
GROUP = {"put": "拿着走", "grab": "去抓"}
LINE = {"put": 2.73, "grab": 4.07}
WHY = ("走不到 3 毫米", "有一支没有那件事", "有一支掉过")
PART = (("0～7", 0, 7), ("8～15", 8, 15), ("16～23", 16, 23), ("24 以上", 24, 1000))
OO = math.inf


def load(path):
    with np.load(path) as z:
        if json.loads(str(z["meta"]))["state_objects"] != NAMES:
            raise ValueError("次序变了")
        return {c: z[c] for c in ("action_cmd", "held", "own", "state_eef_pos", "state_obj_pos", "cap_bodies", "cap_contact_step", "cap_contact_body")}


def ending(own, held):
    """为什么结束：最后连着 10 个任务步都成立（停的步不算、断开）是 done，不然要正好走满 300 个任务步。"""
    run = 0
    for h, y in zip(held[::-1], own[::-1]):
        if h > 0 or y != 1:
            break
        run += 1
    if run >= 10:
        return "done"
    if int((held == 0).sum()) != 300:
        raise ValueError("没做成，也没走满就结束了")
    return "timeout"


def plate(r):
    """哪几行里夹爪碰着盘子。"""
    b = [str(x) for x in r["cap_bodies"]]
    return {int(s) for s, (i, j) in zip(r["cap_contact_step"], r["cap_contact_body"]) for p, q in ((b[i], b[j]), (b[j], b[i])) if p == "plate_1_main" and q.startswith("gripper0")}


def one(job):
    """一个编号，五支。"""
    paths, k, e = job
    R = {w: load(p) for w, p in paths.items()}
    rest = {w: [i for i, h in enumerate(r["held"].tolist()) if h > 0] for w, r in R.items()}
    t = rest[C][0]
    if any(rest[w] != list(range(t, t + 80)) for w in (M, L, C)) or rest[D] or rest[A]:
        raise ValueError("停的地方不对")
    H, O, c = R[C]["state_eef_pos"], R[C]["state_obj_pos"], R[C]["action_cmd"][:, 6]
    v, g, phase = H[t] - H[t - 1], GRAB.get(k), "别的"
    if g is not None:
        shut = [i for i in range(t) if c[i] > 0]
        up = [i for i in shut if O[i + 1, g, 2] - O[0, g, 2] > 0.03]
        phase = "去抓" if not shut else "拿着走" if up and min(c[up[0]: t]) >= 0 else "别的"
    X, h = {}, math.hypot(v[0], v[1])
    for w, r in R.items():
        p, o, a, start = r["state_eef_pos"], r["state_obj_pos"], r["action_cmd"][:, 6].tolist(), t + len(rest[w])
        T = len(a)
        x = {"won": 1 in r["own"].tolist(), "left": T - start, "end": ending(r["own"], r["held"]), "go": None, "go16": None, "spot": None, "wait": None, "drop": None, "why": None, "short": None, "side": None, "far": None}
        for n, key in ((8, "go"), (16, "go16")):
            if start + n <= T:
                x[key] = [float(p[start + n, i] - p[t, i]) for i in range(3)]
        if phase != "别的":
            sign, src = (1, p) if phase == "去抓" else (-1, o[:, g])
            hit = [i for i in range(start, T) if a[i] * sign > 0][:1]
            if hit:
                x["spot"], x["wait"] = [float(src[hit[0], 0]), float(src[hit[0], 1])], hit[0] - start
            why = [] if hit else ["没合过爪" if phase == "去抓" else "没张过爪"]
            if phase == "拿着走":
                x["drop"] = max(math.dist(o[i, g] - p[i], o[t, g] - p[t]) for i in range(t, (hit[0] if hit else T) + 1)) > 0.08
                why += ["掉过"] * x["drop"]
            x["why"] = "，也".join(why) or None
        X[w] = x
    if phase != "别的":
        for x in X.values():
            if not x["why"] and not X[D]["why"]:
                a, b = (1000 * (x["spot"][i] - X[D]["spot"][i]) for i in (0, 1))
                x["short"], x["side"], x["far"] = (a * v[0] + b * v[1]) / h, (b * v[0] - a * v[1]) / h, math.hypot(a, b)
    two = (X[C], X[D])
    out = "别的阶段" if phase == "别的" else WHY[0] if 1000 * h < 3 else WHY[1] if any(x["spot"] is None for x in two) else WHY[2] if any(x["drop"] for x in two) else "封的"
    return {"k": k, "e": e, "t": t, "phase": phase, "v": v.tolist(), "level": 1000 * h, "out": out, "moving": math.dist(H[t], H[t - 1]) >= 0.005 and all(x["go"] for x in two), "touch": k == 6 and t - 1 in plate(R[C]), "X": X}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    for n, v in (("l", "runs/gen2_coast/one"), ("f", "runs/gen2_pause/bcd"), ("a", "runs/gen2_pause/a")):
        ap.add_argument(f"--{n}", default=v)
    for n, v in (("starts", 50), ("draws", 10_000), ("n", 100)):
        ap.add_argument(f"--{n}", type=int, default=v)
    z = ap.parse_args()
    if not Path(z.root).is_dir():
        raise SystemExit(f"没有 {z.root}")
    S, N, out = z.starts, z.draws, {}
    files = lambda k, e: {w: f"{d}/steps/{c}_i{k:02d}_ep{e:03d}.npz" for w, d, c in ((M, f"{z.root}/one", "C"), (L, z.l, "C"), (C, z.f, "C"), (D, z.f, "D"), (A, z.a, "A"))}
    with Pool(12) as pool:
        rows = pool.map(one, [(files(k, e), k, e) for k in KS for e in range(z.n)], 4)
    pick = np.random.default_rng(20270602).integers(0, S, (N, 11, S))
    many = np.stack([(pick == s).sum(2) for s in range(S)], 2)      # 每次重抽、每条指令，每个起点被抽到几次
    half = lambda v: float(np.median(v)) if len(v) else None

    def cut(v, p):
        """排好序的第 p × (N − 1) 个，两边按远近分；分到了权重的那个是无穷，就是无穷。"""
        v = np.sort(v)
        at = p * (len(v) - 1)
        i = at.numerator // at.denominator
        part = [(v[i], 1 - (at - i))] + ([(v[i + 1], at - i)] if at != i else [])
        far = [x for x, _ in part if math.isinf(x)]
        return float(far[0]) if far else float(sum(x * float(w) for x, w in part))

    def ends(v):
        return [cut(v, F(1, 40)), cut(v, F(39, 40))]

    def put(name, ci):
        out.update({f"{name} lo": ci and ci[0], f"{name} hi": ci and ci[1]})

    def spread(items, worst):
        """每次重抽的中位：把抽到的都摊开，取中间两个的平均；缺的记成 worst。"""
        items = sorted(((k, s, worst if v is None else v) for k, s, v in items), key=lambda q: q[2])
        v = np.array([q[2] for q in items])
        c = np.cumsum(many[:, [q[0] for q in items], [q[1] for q in items]], 1)
        n = c[:, -1]
        ok = n > 0
        a, b = (v[(c > j[:, None]).argmax(1)] for j in ((n - 1) // 2, n // 2))      # 从 0 数的第 j 个
        return ((a + b) / 2)[ok], int((~ok).sum())

    def middle(head, items, worst=False):
        """[(指令, 起点, 数)] 的中位和区间。worst：缺的两头当最差；不然缺的不算。"""
        full = [q for q in items if q[2] is not None]
        if not worst:
            items = full
        mid, ci, empty = half([q[2] for q in full]), None, 0
        if items:
            (low, empty), (high, _) = spread(items, -OO), spread(items, OO)
            ci = None if empty else [cut(low, F(1, 40)), cut(high, F(39, 40))]
        out.update({f"{head} all": len(items), f"{head} n": len(full), f"{head} worst": len(items) - len(full), f"{head} starts": len({q[:2] for q in items}), f"{head} mid": mid, f"{head} empty": empty})
        put(head, ci)
        return mid, ci

    # ================================================================ 前两关
    good, mids = {}, {}
    for w, phase in GROUP.items():
        G, h = [r for r in rows if r["phase"] == phase], f"M places {w}"
        B = [r for r in G if r["out"] == "封的"]
        at = lambda r: (r["k"], r["e"] % S)
        out.update({f"{h} n": len(B), f"{h} starts": len({at(r) for r in B})} | {f"{h} count {y}": sum(r["out"] == y for r in G) for y in ("封的", *WHY)})
        for x in SIDE:
            y = [(at(r), r["X"][x]) for r in B]
            got = middle(f"{h} arms {x} short", [(*i, q["short"]) for i, q in y], True)
            if x == M:
                mids[w], good[w] = got[0], got[1] is not None and -LINE[w] < got[1][0] and got[1][1] < LINE[w]
            for c in ("side", "far"):
                middle(f"{h} arms {x} {c}", [(*i, q[c]) for i, q in y])
            out[f"{h} arms {x} side size"] = half([abs(q["side"]) for _, q in y if not q["why"]])
            for _, q in y:
                if q["why"]:
                    out[f"{h} arms {x} why {q['why']}"] = out.get(f"{h} arms {x} why {q['why']}", 0) + 1
        middle(f"{h} near", [(*at(r), None if r["X"][M]["why"] else r["X"][C]["far"] - r["X"][M]["far"]) for r in B], True)
        both = [(r["X"][M], r["X"][C]) for r in B if not r["X"][M]["why"]]
        a, b = half([x["far"] for x, _ in both]), half([y["far"] for _, y in both])
        close = [(x, y) for x, y in both if abs(x["short"]) < LINE[w]]
        out.update({f"{h} passed": good[w], f"{h} same {M}": a, f"{h} same {C}": b, f"{h} same n": len(both), f"{h} same farther": bool(good[w] and a > b), f"{h} each in line": len(close), f"{h} each but farther": sum(x["far"] > y["far"] for x, y in close)})
        middle(f"{h} gain", [(*at(r), r["X"][M]["short"] - r["X"][L]["short"]) for r in B if not r["X"][M]["why"] and not r["X"][L]["why"]])
        lack = [(bool(r["X"][M]["why"]), bool(r["X"][L]["why"])) for r in B]
        out.update({f"{h} lack {n}": lack.count(y) for n, y in (("可比的", (False, False)), ("两边都缺", (True, True)), (f"只缺{M}", (True, False)), (f"只缺{L}", (False, True)))})
        for name, lo, hi in PART if w == "put" else ():
            g = [r["X"] for r in B if lo <= r["X"][D]["wait"] <= hi]
            out[f"{h} groups {name} n"] = len(g)
            for x in (M, L, C):
                y = [q[x]["short"] for q in g if not q[x]["why"]]
                out.update({f"{h} groups {name} {x} n": len(y), f"{h} groups {name} {x} mid": half(y)})

    # ================================================================ 做成
    def differ(p, q):
        """每条指令等权 → (差的精确分数, 下界的精确分数)，百分点。"""
        head, total, parts, curves, tally = f"M pairs {p} − {q}", 0, [], [], np.zeros(5, int)
        for k in KS:
            g = [(r["e"] % S, int(r["X"][p]["won"]), int(r["X"][q]["won"])) for r in rows if r["k"] == k]
            by, size = np.zeros(S, np.int64), np.zeros(S, np.int64)
            for s, u, v in g:
                by[s] += u - v
                size[s] += 1
            if len(g) != z.n or len(set(size.tolist())) != 1:
                raise SystemExit("局数不对")
            sums = many[:, k] @ by
            total = total + sums
            up, down = sum(u > v for _, u, v in g), sum(u < v for _, u, v in g)
            row, m = [len(g), sum(u for _, u, _ in g), sum(v for _, _, v in g), down, up], up + down
            tally += row
            parts.append(F(up - down, len(g)))
            curves.append(sums / len(g))
            out.update({f"{head} each #{k} {c}": int(v) for c, v in zip(("n", "a", "b", "lost", "won"), row)} | {f"{head} each #{k} diff": float(parts[-1]), f"{head} each #{k} p": min(1.0, sum(math.comb(m, i) for i in range(min(up, down) + 1)) * 2 / 2 ** m) if m else 1.0})
            put(f"{head} each #{k}", ends(curves[-1]))
        v, at = sorted(int(x) for x in total), F(1, 40) * (N - 1)
        i, part = at.numerator // at.denominator, at - at.numerator // at.denominator
        low, diff = ((1 - part) * v[i] + part * v[min(i + 1, N - 1)]) * 100 / F(z.n * 11), sum(parts) / 11
        out.update({f"{head} {c}": int(v) for c, v in zip(("n", "a", "b", "lost", "won"), tally)} | {f"{head} diff": float(diff), f"{head} low": [low.numerator, low.denominator]})
        put(head, ends(sum(curves) / 11))
        return 100 * diff, low
    pull, low = differ(M, C)
    free, _ = differ(M, D)
    differ(M, L)
    good["won"] = low > 0
    out.update({"M ok 一": good["put"], "M ok 二": good["grab"], "M ok 三": good["won"], "M passed": all(good.values())})
    for name, g in (*((f"#{k}", [r for r in rows if r["k"] == k]) for k in KS), ("全部", rows), *((p, [r for r in rows if r["phase"] == p]) for p in ("去抓", "拿着走", "别的")), ("推盘子，停点那一步碰着盘子", [r for r in rows if r["touch"]])):
        out.update({f"M won {name} n": len(g)} | {f"M won {name} {w}": sum(r["X"][w]["won"] for r in g) for w in FOUR})
    g = [r for r in rows if r["phase"] == "拿着走"]
    out.update({"M drop n": len(g)} | {f"M drop {w}": sum(r["X"][w]["drop"] for r in g) for w in FOUR})
    out.update({f"M count {y}": n for y in ("别的阶段", "封的", *WHY) if (n := sum(r["out"] == y for r in rows))})

    # ================================================================ 头 8 步补回几成；第 8、16 步
    move = [r for r in rows if r["moving"]]
    dot, sub = (lambda u, v: sum(x * y for x, y in zip(u, v))), (lambda u, v: [x - y for x, y in zip(u, v)])
    top, base = np.zeros((11, S)), np.zeros((11, S))
    for r in move:
        x, i = r["X"], (r["k"], r["e"] % S)
        top[i] += dot(r["v"], sub(x[M]["go"], x[C]["go"]))
        base[i] += dot(r["v"], sub(x[D]["go"], x[C]["go"]))
    a, b = (np.einsum("dks,ks->d", many.astype(float), q) for q in (top, base))
    bad, ratio = int((b <= 0).sum()), float(top.sum() / base.sum())
    out.update({"M back n": len(move), "M back ratio": ratio, "M back bad": bad})
    put("M back", None if bad else ends(a / b))
    three = [r for r in move if all(r["X"][w]["go16"] for w in (L, C, D))]
    four = [r for r in three if r["X"][M]["go16"]]
    out.update({"M late sealed": len(three), "M late n": len(four)})
    for r in three:
        if not r["X"][M]["go16"]:
            y = f"M late short {r['X'][M]['end']}"
            out[y] = out.get(y, 0) + 1
    for n, key in ((8, "go"), (16, "go16")):
        for w in (M, L, C):
            out[f"M late {n} {w}"] = sum(1000 * math.dist(r["X"][w][key], r["X"][D][key]) for r in four) / len(four) if four else None

    # ================================================================ 预测
    late = out[f"M late 16 {M}"]
    say = {"Claude 1": (mids["put"], "-1.5", "0.5", good["put"]), "Claude 2": (mids["grab"], "-3", "0", good["grab"]), "Claude 3": (pull, "0.3", "2.2", not good["won"]), "Claude 4": (ratio, "0.9", "1.15", True), "Claude 5": (free, "-1.8", "0.4", True), "Claude 6": (late, "5", "10", True),
           "Astra 1": (mids["put"], "-3.5", "0.5", not good["put"]), "Astra 2": (mids["grab"], "-2.8", "0.5", good["grab"]), "Astra 3": (pull, "-0.5", "1.8", not good["won"]), "Astra 4": (ratio, "0.88", "1.12", True), "Astra 5": (free, "-2.6", "-0.3", True), "Astra 6": (late, "7", "13", True)}
    out.update({f"预测 {k}": "不可判" if v is None else "成立" if more and F(lo) <= F(v) <= F(hi) else "不成立" for k, (v, lo, hi, more) in say.items()})
    word = lambda v: [word(x) for x in v] if isinstance(v, list) else ("正无穷" if v > 0 else "负无穷") if isinstance(v, float) and math.isinf(v) else v
    arms = {f"{w} #{r['k']} {r['e']}": list(r["X"][w].values()) for r in rows for w in r["X"]}
    line = {f"#{r['k']} {r['e']}": [r[c] for c in ("t", "phase", "v", "level", "out", "moving", "touch")] for r in rows}
    print(json.dumps({"数": {k: word(v) for k, v in out.items()}, "支": arms, "行": line}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
