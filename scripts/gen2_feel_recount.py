"""继续时把手感还回去（I）：另写的一份重算（docs/gen2/resume_feel.md 第 6 节第 7 条）。只用 numpy 和标准库，不导入 cerebel：从原始的逐步记录重算报表里的每一个数，和报表用的程序各写各的。

    python scripts/gen2_feel_recount.py runs/gen2_feel      # 打印一个 JSON：{名字: 数}；gen2_feel.py verify 会叫它，并逐项比
停点照随机表算，谁进分母、谁碰过盘子由 A 的记录另算。时间一律用环境步：谓词第一次成立的是第几行，自己数，不看记录里的 first。
"""
import argparse
import json
import math
from fractions import Fraction as F
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CAPS = [151, 91, 101, 68, 192, 88, 180, 107, 93, 83, 165]
H, PLATE = 80, "plate_1"
COLS = ["own", "held", "state_eef_pos", "state_eef_quat", "state_gripper_qpos", "state_obj_pos", "cap_bodies", "cap_contact_step", "cap_contact_body", "fed_action"]


def read(p):
    if not Path(p).exists():
        return None
    with np.load(p) as z:
        return {"m": json.loads(str(z["meta"])), **{c: z[c] for c in COLS if c in z.files}}


def success(r):
    """(谓词第一次为真的那一行，从 1 数；到那一行为止没停的步数)。"""
    for i, v in enumerate(r["own"]):
        if v == 1:
            return i + 1, int((r["held"][: i + 1] == 0).sum())
    return None, None


def contacts(r):
    """每一步夹爪碰没碰盘子，[步数 + 1]，第 0 个空着。"""
    out, name = np.zeros(len(r["own"]) + 1, bool), [str(x) for x in r["cap_bodies"]]
    for s, pair in zip(r["cap_contact_step"], r["cap_contact_body"]):
        x = [name[int(i)] for i in pair]
        if any(a.startswith("gripper0") and b == PLATE + "_main" for a, b in (x, x[::-1])):
            out[int(s) + 1] = True
    return out


def leaves(r, a):
    """手抬离盘子没有：0 抬离，1 先做成，2 提早结束，3 都没有。"""
    end, z, hit, T = success(r)[0], r["state_eef_pos"][:, 2], contacts(r), len(r["own"])
    for s in range(a + 1, a + 61):
        if s > T or end is not None and s >= end:
            break
        if s - 2 > a and z[s] - z[a] > 0.03 and not (hit[s] or hit[s - 1] or hit[s - 2]):
            return 0
    if end is not None and end - a <= 60:
        return 1
    return 2 if T - a < 60 else 3


def finger(r, t):
    before, after = r["state_gripper_qpos"][t], r["state_gripper_qpos"][t + H]
    j = 0 if abs(after[0] - before[0]) >= abs(after[1] - before[1]) else 1
    if abs(after[j] - before[j]) < 0.001:
        return "没弹开"
    end = success(r)[0]
    for n in range(1, 61):
        s = t + H + n
        if s > len(r["own"]) or end is not None and s >= end:
            break
        if (r["state_gripper_qpos"][s, j] - after[j]) / (before[j] - after[j]) >= 0.5:
            return n
    return "没有"


def turn(p, q):
    """两个朝向差几度（四元数 xyzw）。用虚部的长度和实部一起算，角度小的时候也准。"""
    x, y, z, w = p
    P = np.array([[w, z, -y, -x], [-z, w, x, -y], [y, -x, w, -z], [x, y, z, w]])      # q × p 的共轭
    a = P @ np.asarray(q)
    return math.degrees(2 * math.atan2(float(np.linalg.norm(a[:3])), abs(float(a[3]))))


def one(job):
    root, k, e, t = job
    A = read(f"{root}/a/steps/A_i{k:02d}_ep{e:03d}.npz")
    done = success(A)[1]
    x = {"k": k, "e": e, "on": done is None or done > t, "A": int(done is not None and done <= 300)}
    R = {w: read(f"{root}/cde/steps/{w}_i{k:02d}_ep{e:03d}.npz") for w in "CDE"}
    if {w for w in "CDE" if R[w]} != (set("CDE" if k == 6 else "CE") if x["on"] else set()):
        raise SystemExit(f"#{k} {e} 号跑了哪些，和另算的分母不同")
    if not x["on"]:
        return x
    x["touch"] = bool(k == 6 and contacts(A)[t])
    for w, r in R.items():
        if r:
            n = success(r)[1]
            x[w] = int(n is not None and n <= 300)
    c, d = R["C"], R["E"]
    x["mm"], x["deg"] = 1000 * math.dist(d["state_eef_pos"][t], d["state_eef_pos"][t + H]), turn(d["state_eef_quat"][t], d["state_eef_quat"][t + H])
    x["slid"] = max(1000 * math.dist(a, b) for a, b in zip(c["state_obj_pos"][t], c["state_obj_pos"][t + H]))
    if x["touch"]:
        i = c["m"]["state_objects"].index(PLATE)
        base = {"C": t + H, "D": t, "E": t + H}
        push = {w: 50 * np.array([sum(float(v) for v in R[w]["fed_action"][:, j]) for j in range(3)]) for w in "CDE"}
        x["push"] = {w: float(push[w][1]) for w in "CDE"}
        x["gap"] = {w: math.dist(push[w], push["D"]) for w in "CE"}
        x["ran"] = {w: min(8, len(R[w]["own"]) - base[w]) for w in "CDE"}
        x["go"] = {w: [1000 * float(p[base[w] + x["ran"][w], 1] - p[base[w], 1]) for p in (R[w]["state_eef_pos"], R[w]["state_obj_pos"][:, i])] for w in "CDE"}
        x["leave"], x["bent"] = {w: leaves(R[w], base[w]) for w in "CDE"}, {w: finger(R[w], t) for w in "CE"}
    return x


def mcnemar(a, b):
    n = a + b
    return min(1.0, sum(math.comb(n, i) for i in range(min(a, b) + 1)) * 2 / 2 ** n) if n else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    for k, v in (("many", 400), ("few", 50), ("starts", 50), ("draws", 10_000), ("enough", 150)):
        ap.add_argument(f"--{k}", type=int, default=v)
    a = ap.parse_args()
    S, U = a.starts, np.random.default_rng(20270321).random((11, 400))
    jobs = [(a.root, k, e, 1 + int(U[k, e] * CAPS[k])) for k in range(11) for e in range(a.many if k == 6 else a.few)]
    with Pool(12) as pool:
        X = pool.map(one, jobs, 8)
    on, pick, out, exact, low = [x for x in X if x["on"]], np.random.default_rng(20270322).integers(0, S, (a.draws, 11, S)), {}, {}, {}
    G = [x for x in on if x["touch"]]
    rest = [k for k in range(11) if k != 6]
    for name, p, q, ks, use in (("E-C 接触组", "E", "C", [6], lambda x: x["touch"]), ("E-D 接触组", "E", "D", [6], lambda x: x["touch"]), ("D-C 接触组", "D", "C", [6], lambda x: x["touch"]), ("E-C 没碰着", "E", "C", [6], lambda x: not x["touch"]), ("D-C 没碰着", "D", "C", [6], lambda x: not x["touch"]),
                                ("E-C 全部", "E", "C", [6], bool), ("E-D 全部", "E", "D", [6], bool), ("D-C 全部", "D", "C", [6], bool), ("E-C 另十条", "E", "C", rest, bool)):
        by = {k: [x for x in on if x["k"] == k and use(x)] for k in ks}
        if not all(by.values()):
            continue
        curves, parts, tally = [], [], np.zeros(5, int)
        for k in ks:
            top, bot = np.zeros(a.draws), np.zeros(a.draws)
            for s in range(S):                                      # 每个起点被抽到几次 × 它的差、它的对数
                times, mine = (pick[:, k] == s).sum(1), [x for x in by[k] if x["e"] % S == s]
                top += times * sum(x[p] - x[q] for x in mine)
                bot += times * len(mine)
            with np.errstate(invalid="ignore", divide="ignore"):
                curves.append(top / bot)
            won, lost = sum(x[p] > x[q] for x in by[k]), sum(x[p] < x[q] for x in by[k])
            parts.append(F(won - lost, len(by[k])))
            row = [len(by[k]), sum(x[p] for x in by[k]), sum(x[q] for x in by[k]), lost, won]
            tally += row
            lo, hi = np.quantile(curves[-1], [0.025, 0.975])
            out.update({f"{name} #{k} {c}": v for c, v in zip(("n", p, q, "lost", "won"), row)} | {f"{name} #{k} diff": float(parts[-1]), f"{name} #{k} p": mcnemar(won, lost), f"{name} #{k} lo": float(lo), f"{name} #{k} hi": float(hi)})
        exact[name] = sum(parts) / len(parts)
        lo, hi = np.quantile(sum(curves) / len(curves), [0.025, 0.975])
        low[name] = float(lo)
        out.update({f"{name} {c}": int(v) for c, v in zip(("n", p, q, "lost", "won"), tally)} | {f"{name} diff": float(exact[name]), f"{name} lo": float(lo), f"{name} hi": float(hi)})
    enough, two = len(G) >= a.enough, low["E-C 另十条"] * 100 > -5
    main_ = enough and low["E-C 接触组"] > 0
    out.update({"接触组": len(G), "主判据": "证据不够，不判" if not enough else "过" if main_ else "没过", "第二条": bool(two), "那道门": exact["E-C 全部"] > 0, "过没过": bool(main_ and two), "追回几成": float(exact["E-C 接触组"] / exact["D-C 接触组"]) if enough and low["D-C 接触组"] > 0 else None})
    for k in range(11):
        mine = [x for x in X if x["k"] == k]
        out.update({f"before #{k}": sum(not x["on"] for x in mine), f"total #{k}": len(mine), f"A #{k}": sum(x["A"] for x in mine if x["on"])})
    mid = lambda v: float(np.median(v)) if len(v) else None
    out.update({"停过": len(on), "没换的": sum(x["mm"] > 20 or x["deg"] > 10 for x in on), "手最多挪": max(x["mm"] for x in on), "手最多转": max(x["deg"] for x in on), "东西挪 2 厘米以上": sum(x["slid"] >= 20 for x in on), "东西挪 中位": mid([x["slid"] for x in on]), "东西挪 最多": max(x["slid"] for x in on)})
    for w in "CE":
        g, b = [x["gap"][w] for x in G], [x["bent"][w] for x in G]
        out.update({f"差 {w} half": mid(g), f"差 {w} nine": float(np.quantile(g, 0.9)) if g else None, f"差 {w} wide": sum(v >= 200 for v in g), f"顶弯 {w} 没弹开": b.count("没弹开"), f"顶弯 {w} 没有": b.count("没有"), f"顶弯 {w} 有": sum(type(v) is int for v in b), f"顶弯 {w} half": mid([v for v in b if type(v) is int])})
    for w in "CDE":
        full = [x["go"][w] for x in G if x["ran"][w] == 8]
        out.update({f"往前 {w}": mid([x["push"][w] for x in G]), f"走了 {w} n": len(full), f"走了 {w} hand": mid([v[0] for v in full]), f"走了 {w} plate": mid([v[1] for v in full])} | {f"抬离 {w} {n}": sum(x["leave"][w] == i for x in G) for i, n in enumerate(("抬离", "先做成", "提早结束", "都没有"))})
    pair = [x["go"]["E"][1] - x["go"]["C"][1] for x in G if x["ran"]["E"] == x["ran"]["C"] == 8]
    out.update({"不足 8 步": sum(x["ran"][w] < 8 for x in G for w in "CDE"), "盘子 E-C": mid(pair), "盘子 对": len(pair)})
    # 十一条预测
    ec, ed, more, whole = (100 * exact[k] for k in ("E-C 接触组", "E-D 接触组", "E-C 另十条", "E-C 全部"))
    n, plate = len(G), out["盘子 E-C"]
    share = lambda v: F(100 * v, n)
    verdict = {"Claude 1": main_ and 8 <= ec <= 24, "Claude 2": -12 <= ed <= 4, "Claude 3": share(out["抬离 E 抬离"]) <= 28, "Claude 4": two and -2 <= more <= F(5, 2), "Claude 5": share(out["差 E wide"]) <= 1 and 20 <= share(out["差 C wide"]) <= 50, "Claude 6": plate is not None and 6 <= plate <= 16,
               "Astra 1": main_ and 7 <= ec <= 19, "Astra 2": -16 <= ed <= -2, "Astra 3": plate is not None and 2 <= plate <= 15, "Astra 4": two and F(-5, 2) <= more <= 2, "Astra 5": 2 <= whole <= 12}
    out.update({f"预测 {k}": "成立" if v else "不成立" for k, v in verdict.items()})
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
