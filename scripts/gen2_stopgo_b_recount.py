"""停、继续、换、取消 · 乙：另写的一份重算（docs/gen2/stop_go.md 第 13 节第 6 条）。只用 numpy 和标准库，不导入 cerebel：从原始的逐步记录重算报表里的每一个数，和报表用的程序各写各的。

    python scripts/gen2_stopgo_b_recount.py runs/gen2_stopgo_b      # 打印一个 JSON：{名字: 数}；gen2_stopgo_b.py verify 会叫它，并逐项比
停点、分母、做成、差、区间、McNemar、整串的阶段、停着时交还、误锁、十条预测。读不到清单和存盘的分母：文件在哪就算哪，停点照随机表算。
"""
import argparse
import json
import math
from fractions import Fraction as F
from multiprocessing import Pool
from pathlib import Path

import numpy as np

N = [151, 91, 101, 68, 192, 88, 180, 107, 93, 83, 165]
WHERE, NAMES = [1, 5, 9], ["拿起，合爪以前", "拿起，合爪以后", "停着等", "放，张爪以前", "放，张爪以后", "停满", "抬手", "移位", "开炉子"]


def read(p, *cols):
    if not Path(p).exists():
        return None
    with np.load(p) as z:
        return [json.loads(str(z["meta"]))] + [z[c] for c in cols]


def hit(p):
    """第几个没停的步，谓词第一次为真；没有 → None。没有这个文件 → "没有"。"""
    x = read(p, "own", "held")
    if x is None:
        return "没有"
    own = x[1][x[2] == 0]
    i = int(np.argmax(own == 1)) + 1
    return i if (own == 1).any() and i <= 300 else None


def basic(job):
    root, k, e = job
    return [hit(f"{root}/{d}/steps/{w}_i{k:02d}_ep{e:03d}.npz") for d, w in (("a", "A"), ("cd", "C"), ("cd", "D"))]


def chain(job):
    root, k, e, t = job
    m, want, fire, count, instr = read(f"{root}/flow/steps/A_{k}_ep{e:03d}.npz", f"pred{k}", "pred_stove", "count", "instr")
    lit = np.flatnonzero((instr == 4) & (count == 10))
    end = int(lit[0]) + 1 if len(lit) else len(count) if m["finish"].startswith("handback") else None
    out = {"on": end is None or end > t, "A": int(want[-1] and fire[-1])}
    x = read(f"{root}/flow_c/steps/C_{k}_ep{e:03d}.npz", f"pred{k}", "pred_stove", "pause", "action_cmd", "lift", "phase")
    if x is None:
        return out
    m, want, fire, pause, cmd, lift, phase = x
    T = len(pause)
    i = m["layer"][0]["info"]
    where = {"wait": 2, "rest": 5, "lift": 6, "reposition": 7}.get(i["phase"])
    if where is None:                                               # 照策略做的：在做哪句，爪子合过、张过没有
        shut = (cmd[:t, 6] > 0).any()
        said = next((c["step"] for c in m["commands"] if c["step"] > 0 and c["kind"] == "instruct"), t)
        where = 8 if "stove" in i["doing"] and "bowl" not in i["doing"] else 3 + int((cmd[said:t, 6] < 0).any()) if i["doing"].startswith("put") else int(shut)
    return dict(out, C=int(want[-1] and fire[-1]), stage=where, gone=None if pause[-1] <= 0 or not m["finish"].startswith("handback") else "停着时" if pause[-1] <= 80 else "继续时", resumed=int(T > t + 80 and pause[t + 80] == 0), stuck=int(m["finish"] == "handback:not_clear"))


def mcnemar(a, b):
    n = a + b
    return min(1.0, sum(math.comb(n, i) for i in range(min(a, b) + 1)) * 2 / 2 ** n) if n else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    for k, v in (("episodes", 100), ("starts", 50), ("draws", 10_000), ("drops", 10)):
        ap.add_argument(f"--{k}", type=int, default=v)
    a = ap.parse_args()
    E, S = a.episodes, a.starts
    ub, uc = np.random.default_rng(20270201).random((11, 100)), np.random.default_rng(20270202).random((3, 100))
    tb = [[1 + int(ub[k, e] * N[k]) for e in range(E)] for k in range(11)]
    tc = [[1 + int(uc[i, e] * 340) for e in range(E)] for i in range(3)]
    with Pool(12) as pool:
        got = pool.map(basic, [(a.root, k, e) for k in range(11) for e in range(E)], 16)
        ch = pool.map(chain, [(a.root, k, e, tc[i][e]) for i, k in enumerate(WHERE) for e in range(E)], 4)
    first = np.array(got, dtype=object).reshape(11, E, 3)
    on = np.array([[first[k, e, 0] is None or first[k, e, 0] > tb[k][e] for e in range(E)] for k in range(11)])
    assert all((first[k, e, 1] == "没有") == (first[k, e, 2] == "没有") == (not on[k, e]) for k in range(11) for e in range(E)), "跑了哪些，和另算的分母不同"
    ok = {w: np.array([[int(first[k, e, i] not in (None, "没有")) for e in range(E)] for k in range(11)]) for i, w in enumerate("ACD")}
    pick, out, exact = np.random.default_rng(20270203).integers(0, S, (a.draws, 11, S)), {"total": 11 * E}, {}
    for name, x, y, ks in (("C-A", "C", "A", range(11)), ("C-D", "C", "D", range(11)), ("D-A", "D", "A", range(11)), ("C-A rest", "C", "A", [0, 1, 2, 3, 4, 5, 7, 8, 9, 10])):
        curves, parts, tally = [], [], np.zeros(5, int)
        for k in ks:
            use = on[k]
            d = (ok[x][k] - ok[y][k]) * use
            top, low = (np.zeros((S, a.draws)) for _ in range(2))
            for s in range(S):                                      # 每个起点被抽到几次 × 它的差、它的回合数
                times = (pick[:, k] == s).sum(1)
                top[s], low[s] = times * d[s::S].sum(), times * use[s::S].sum()
            curves.append(top.sum(0) / low.sum(0))
            n, won, lost = int(use.sum()), int((d > 0).sum()), int((d < 0).sum())
            parts.append(F(won - lost, n))
            row = [n, int((ok[x][k] * use).sum()), int((ok[y][k] * use).sum()), lost, won]
            tally += row
            lo, hi = np.quantile(curves[-1], [0.025, 0.975])
            out.update({f"{name} #{k} {c}": v for c, v in zip(("n", x, y, "lost", "won"), row)} | {f"{name} #{k} diff": float(parts[-1]), f"{name} #{k} p": mcnemar(won, lost), f"{name} #{k} lo": float(lo), f"{name} #{k} hi": float(hi)})
        exact[name] = sum(parts) / len(parts) * 100, [p * 100 for p in parts]
        lo, hi = np.quantile(sum(curves) / len(curves), [0.025, 0.975])
        out.update({f"{name} {c}": int(v) for c, v in zip(("n", x, y, "lost", "won"), tally)} | {f"{name} diff": float(sum(parts) / len(parts)), f"{name} lo": float(lo), f"{name} hi": float(hi)})
    passed = out["passed"] = bool(out["C-A lo"] * 100 > -5)
    out.update({f"before #{k}": int((~on[k]).sum()) for k in range(11)})
    # 整串
    blocks = {k: ch[i * E: (i + 1) * E] for i, k in enumerate(WHERE)}
    live = [r for r in ch if r["on"]]
    assert all(("C" in r) == r["on"] for r in ch), "整串跑了哪些，和另算的分母不同"
    sums = lambda g: {"n": len(g), "A": sum(r["A"] for r in g), "C": sum(r["C"] for r in g), "lost": sum(r["A"] > r["C"] for r in g), "won": sum(r["C"] > r["A"] for r in g), "gone": sum(r["gone"] is not None for r in g), "stuck": sum(r["stuck"] for r in g)}
    each = {k: sums([r for r in g if r["on"]]) for k, g in blocks.items()}
    flow = sum(F(v["C"] - v["A"], v["n"]) for v in each.values()) / 3
    for k, v in each.items():
        out.update({f"chain {k} {c}": v[c] for c in ("n", "A", "C", "lost", "won", "gone")} | {f"chain {k} diff": float(F(v["C"] - v["A"], v["n"])), f"chain {k} before": sum(not r["on"] for r in blocks[k])})
    for i, s in enumerate(NAMES):
        out.update({f"stage {s} {c}": v for c, v in sums([r for r in live if r["stage"] == i]).items()})
    lifts, stuck = out["stage 抬手 n"], out["stage 抬手 stuck"]
    out.update({"chain diff": float(flow), "chain n": len(live), "chain resumed": sum(r["resumed"] for r in live), "chain lifts": lifts, "chain stuck": stuck} | {f"chain lost {w}": sum(r["gone"] == w for r in live) for w in ("停着时", "继续时")})
    # 十条预测
    ca, cd, da, chain_, six = exact["C-A"][0], exact["C-D"][0], exact["D-A"][0], flow * 100, exact["C-A"][1]
    done, worse, free = F(int((~on).sum()) * 100, 11 * E), sum(v < six[6] for v in six), lifts == 0 or stuck == 0
    verdict = {"Claude 1": -3 <= ca <= F(1, 2) and passed, "Claude 2": -3 <= cd <= 0, "Claude 3": worse == 0 and six[6] <= -4, "Claude 4": 10 <= done <= 18, "Claude 5": -5 <= chain_ <= 2 and free,
               "Astra 1": F(-7, 2) <= ca <= F(-1, 2) and passed, "Astra 2": -3 <= cd <= F(-1, 2) and F(-3, 2) <= da <= F(3, 2), "Astra 3": six[6] <= -5 and worse <= 2, "Astra 4": 11 <= done <= 17, "Astra 5": -6 <= chain_ <= 1 and free}
    out.update({f"预测 {k}": "成立" if v else "不成立" for k, v in verdict.items()})
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
