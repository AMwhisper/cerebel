"""碗也靠看第二版（Y2）· 核对和报表这边。Y 的 pair_stats.py 另载一份，文档、清单、方向表、重抽的种子换成第二版的；判据、关一的线和 Y 一个字不差，照 Y 的原文读，再和第二版设计第 5 节那张表对一遍。多的几样写在这里：两个开关开没开，另记的三样，末帧还在不在盘子上，走满 60 轮的几张，双方预测。只用 numpy、标准库和 Y、W 的统计。

    from cerebel.evaluation.pair2_stats import T as yt      # 和 pair_stats 一样用
"""
import re
from functools import cache
from pathlib import Path

import numpy as np

from cerebel.evaluation import pair_stats as old
from cerebel.evaluation.pair2_own import own

FULL, WINDOW, SLIP = 60, 12, 20.0                                   # 走满几轮；报的那一步往前数几步；中间层还当在手里、真的碗离手比拿起来时远了几毫米以上，算掉了（只描述）
T = own(old, DOC=Path(__file__).resolve().parents[3] / "docs/gen2/pair2.md", SHA="9db476dd834a5d2b74e5142358dc68bf7488a8b6f920f19a4c32c93f3ee4f98f", BYTES=10113, TITLE="# 碗也靠看 · 第二版（Y2）· 设计草稿（第 2 稿）",
        OUT="runs/gen2_pair2", X_OUT=old.OUT, SEED_DRAW=20290102, SEED_ANGLE=20290101, START=900,
        old_directions=lambda: np.r_[np.full((400, 20), np.nan), old.directions()[:, 1]])      # 老编号 800～809 照 Y 的表，盘子那一列；Y 那份代码是拿编号减 400 去找的
_sourced, _brief, _report = T.sourced, T.brief, T.report


@cache
def rules():
    """Y 的那几个数；第二版设计第 5 节写的要和它一样。"""
    num, d, t = old.rules(), T.design().decode(), T.text()
    row = lambda k: next(x for x in d.split("\n") if x.startswith(f"| {k}、"))
    n = lambda p, x: tuple(old.st.minus(v) if v[0] in "−+" else float(v) for v in re.search(p, x).groups())
    same = (n(r"下界 > (−\d+) 个百分点", row("一")) == (num.lines["一"],), n(r"至少 (\d+)%；至少 (\d+)/(\d+)；下界 > (−\d+)。三样都要", row("二")) == (100 * float(num.share), num.many, num.of, num.lines["二"]),
            n(r"超过 (\d+) 毫米的，碗、盘子分开数 \| 各不超过 ([\d.]+)%，而且没有一局连着 (\d+) 张", row("三")) == (num.off, 100 * float(num.part), num.run), n(r"上界 < (\+\d+) \|", row("四")) == (num.lines["四"],), n(r"报“放好了”0 局；停对的各至少 (\d+) 局", row("五")) == (num.stop,))
    if not all(same) or "关一的六样、线，也照 Y 第 5 节" not in d or f"default_rng({T.SEED_DRAW})" not in d or f"default_rng({T.SEED_ANGLE})" not in d or f"default_rng({T.SEED_ANGLE}).random((100, 2, 20))" not in t:
        raise ValueError(f"第二版设计写的和 Y 的不一样：{same}")
    return num


def sourced(rec, x, plan):
    """Y 的那些，另加两个开关：规则乙的只有老编号关着；开眼睛的，眼睛那个进程自己报打分的开着。"""
    m = rec["meta"]
    return _sourced(rec, x, plan) + ([] if m.get("near") is (x["batch"] != "old") else ["规则乙的开关不对"]) + ([] if not T.eyed(x) or m["eye"].get("whole") is True and m.get("whole") is True else ["打分的开关没开"])


def brief(rec, x, num=None):
    """Y 的那一行，另加只描述的几样。"""
    r, n = _brief(rec, x, num), np.arange(1, T.active(rec) + 1)
    r["still"] = bool(len(n) and rec["judge"][-1, 0])
    if T.by_eye(x) and len(n):
        good = (rec["hand_new"] > 0) & (rec["hand_kind"] == 0).all(1)
        r |= {"twelve": int(good[n[-1] - WINDOW + 1:n[-1] + 1].sum()) if r["event"] == T.PLACED else None, "stale": (n - rec["hand_of"][n, 0]).tolist()}
        L = r["lift"]
        away = np.linalg.norm(rec["state_obj_pos"][:, 0] - rec["state_eef_pos"], axis=1)
        r["slipped"] = 0 if L is None else int((rec["hand_held"][n] & (1000 * (away[n] - away[L]) > SLIP)).sum())
    if T.eyed(x):
        for w in T.WHAT:
            k, s = rec[f"{w}_rounds"][1:], rec[f"{w}_start"][1:]
            r[w]["full"] = [int((k[np.arange(len(k)), np.maximum(s, 0)][s >= 0] == FULL).sum()), int((k == FULL).any(1).sum())]
        fit = rec["bowl_why"][n] == 0
        gap, grip = 1000 * np.linalg.norm(rec["bowl_pos"][n] - rec["eye_hand"][n, :3], axis=1), 1000 * (rec["eye_hand"][n, 7] - rec["eye_hand"][n, 8])
        r["apart"] = [[float(a), float(b)] if f else None for a, b, f in zip(gap, grip, fit)]
    return r


def report(rows, num=None):
    R, main = _report(rows, num), lambda w: [r for r in rows if r["batch"] == "main" and r["arm"] == w]
    both = {T.SAY[w]: main(w) for w in (T.IDEAL, T.PAIR)}
    count = lambda v: {str(k): v.count(k) for k in range(WINDOW + 1)}
    R["末帧还在盘子上"] = {T.SAY[w]: sum(r["still"] for r in main(w)) for w in (T.TRUTH, T.IDEAL, T.PAIR)}
    R["另记"] = {"报的那一步往前 12 步，几步是当步新看清两样的": {k: count([r["twelve"] for r in Y if r["twelve"] is not None]) for k, Y in both.items()}, "手上的碗是几步以前拍的": {k: T.spreads([v for r in Y for v in r.get("stale", ())]) for k, Y in both.items()},
               "碗掉了还当在手里": {k: {"局": sum(r.get("slipped", 0) > 0 for r in Y), "步": sum(r.get("slipped", 0) for r in Y), "逐局": [[r["cell"], r["episode"], r["slipped"]] for r in Y if r.get("slipped")]} for k, Y in both.items()},
               "手离看到的碗": T.spreads([v[0] for r in both[T.SAY[T.PAIR]] for v in r.get("apart", ()) if v]), "那时两指张开": T.spreads([v[1] for r in both[T.SAY[T.PAIR]] for v in r.get("apart", ()) if v]), "没对上、记空的": sum(v is None for r in both[T.SAY[T.PAIR]] for v in r.get("apart", ()))}
    R["走满 60 轮"] = {t: {"当选的起点": sum(r[w]["full"][0] for r in rows if T.eyed(r)), "有一个起点": sum(r[w]["full"][1] for r in rows if T.eyed(r)), "局": sum(r[w]["full"][1] > 0 for r in rows if T.eyed(r))} for t, w in zip(T.THING, T.WHAT)}
    return R


def predictions(R, one):
    """第二版的双方预测逐条判，连着写的都对才算 → [(谁, 第几条, 说的, 实际, 成立没有)]。"""
    from fractions import Fraction as F
    C, V, S, G, E = R["五条"], R["判"], R["五格合起来"]["看图"], R["半路没了"], R["看图五格"]
    hold = lambda v, a, b: F(str(a)) <= v <= F(str(b))
    d, say = {k: C[k]["diff"] for k in C}, F(100 * S["说对"], S["报了"]) if S["报了"] else F(-1)
    big = {t: F(100 * E[t]["超过 10 毫米"], E[t]["对上了"]) if E[t]["对上了"] else F(100) for t in T.THING}
    run, halt, stop = E["碗"]["最长连着超过"], len(E["误停"]), [G[t]["停对"] for t in T.THING]
    clean = V["五"] and all(G[t]["报放好了"] == 0 for t in T.THING)
    f, ok = lambda v: f"{float(v):+.2f}", lambda b: "过" if b else "没过"
    said = {1: ok(one), 2: f"{ok(V['一'])}，{f(d['一'])}", 3: f"{ok(V['二'])}；报了的里说对 {float(say):.1f}%，说对 {S['说对']} 局，差 {f(d['二'])}", 4: f"{ok(V['三'])}；碗 {float(big['碗']):.3f}%，最长连着 {run} 张；盘子 {float(big['盘子']):.3f}%",
            5: f"{ok(V['四'])}，{f(d['四'])}", 6: f"{ok(V['五'])}；" + "，".join(f"{t}没了报“放好了” {G[t]['报放好了']} 局、停对 {G[t]['停对']}" for t in T.THING), 7: f"{halt} 局"}
    small = big["碗"] < F("0.05") and big["盘子"] < F("0.01")
    rows = [("Claude", "第一条过，差在 −2.5～+0.8", V["一"] and hold(d["一"], -2.5, 0.8)), ("Claude", "第二条过：报了的里说对 96.5%～99.5%；说对 462～488 局；差在 −3.5～+0.6", V["二"] and hold(say, 96.5, 99.5) and 462 <= S["说对"] <= 488 and hold(d["二"], -3.5, 0.6)),
            ("Claude", "第三条过：碗超过 10 毫米的不到 0.05%，最长连着不到 4 张；盘子不到 0.01%", V["三"] and small and run < 4), ("Claude", "第四条过，差在 −1.5～+1.0", V["四"] and hold(d["四"], -1.5, 1)), ("Claude", "第五条过，报“放好了”0 局，停对的各 39～40", clean and all(39 <= v <= 40 for v in stop)), ("Claude", "误停 4～12 局", 4 <= halt <= 12),
            ("Astra", "第一条过，差在 −2.0～+1.0", V["一"] and hold(d["一"], -2, 1)), ("Astra", "第二条过：报了的里说对 96%～99%；说对 458～480 局；差在 −3.5～+1.0", V["二"] and hold(say, 96, 99) and 458 <= S["说对"] <= 480 and hold(d["二"], -3.5, 1)),
            ("Astra", "第三条过：碗超过 10 毫米的不到 0.05%，最长连着 2～4 张；盘子不到 0.01%", V["三"] and small and 2 <= run <= 4), ("Astra", "第四条过，差在 −1.6～+1.0", V["四"] and hold(d["四"], -1.6, 1)), ("Astra", "第五条过，报“放好了”0 局，两样停对的各 38～40", clean and all(38 <= v <= 40 for v in stop)), ("Astra", "误停 5～14 局", 5 <= halt <= 14)]
    return [(who, i, "关一六样都过" if i == 1 else rows[6 * k + i - 2][1], said[i], bool(one if i == 1 else rows[6 * k + i - 2][2])) for k, who in enumerate(("Claude", "Astra")) for i in range(1, 8)]


vars(T).update(rules=rules, sourced=sourced, brief=brief, report=report, predictions=predictions)


if __name__ == "__main__":
    from collections import Counter
    num, X = T.rules(), T.registered()
    assert T.st.sha_of(T.design()) == T.SHA and Counter(x["batch"] for x in X) == {"main": 1500, "check": 100, "gone_bowl": 40, "gone_plate": 40, "none_bowl": 10, "none_plate": 10, "old": 30, "time": 10} and len({x["path"] for x in X}) == 1740
    assert {x["old"] for x in X if x["old"]} == {f"runs/gen2_pair/main/steps/{c}_truth_ep{e}.npz" for c in ("here", "moved", "slide") for e in range(800, 810)} and min(x["episode"] for x in X if x["batch"] != "old") == 900
    assert T.old_directions()[805 - 400].tolist() == old.directions()[5, 1].tolist() and not np.array_equal(T.directions(), old.directions()) and old.SEED_DRAW == 20280402 and old.rules() is num and old.brief is not T.brief
    print("清单、判据的线和 Y 一样、方向表：自检通过", {k: v for k, v in vars(num).items() if k != "w"})
