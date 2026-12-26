"""拿起、停住、等我说放哪儿：主数、三个差值、门槛、预测和各张表（设计见 docs/gen2/pick_wait.md 第 5、7、9 节）。只用 numpy。

rows = [pickwait_stats.row_of(rec) …]，第二关 12 格 × 200。区间都按 50 个起点整簇重抽 10,000 次，default_rng(20261230)，各项共用同一批抽样；估计用整数算，不四舍五入。
同一开头（载体、等多久、编号）的三个去向在等待结束之前是同一段，触发、窗口、滑动只计一次。
"""
from fractions import Fraction

import numpy as np

from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation.pickwait_design import CARRIER_NAMES, CELLS, CI_SEED, DRAWS, GATE_MAIN, GATE_STAY, MAIN_WAIT, SECOND, STARTS
from cerebel.evaluation.pickwait_stats import WINDOWS
from cerebel.evaluation.redirect_design import NAMES, SOURCES

OPENS = (("stove", 20), ("stove", 80), ("stove", 200), ("new", 80))
DIFFS = {"等 4 秒 − 等 1 秒": (("stove", 80), ("stove", 20)), "等 10 秒 − 等 1 秒": (("stove", 200), ("stove", 20)), "新说法 − 现成那句（都等 4 秒）": (("new", 80), ("stove", 80))}
MAIN = ("stove", MAIN_WAIT)
pct = lambda x: f"{100 * float(x):.1f}%"
pts = lambda x: f"{100 * float(x):+.1f}"
open_name = lambda o: f"{CARRIER_NAMES[o[0]]}，等 {o[1] // SECOND} 秒"


def boot(v, start):
    """逐编号的值 → 平均的 95% 区间。"""
    v, start = np.asarray(v, float), np.asarray(start)
    u = np.unique(start)
    pick = np.random.default_rng(CI_SEED).integers(0, len(u), (DRAWS, len(u)))
    tot, cnt = np.array([v[start == a].sum() for a in u]), np.array([(start == a).sum() for a in u])
    return [float(q) for q in np.quantile(tot[pick].sum(1) / cnt[pick].sum(1), [0.025, 0.975])]


def table_of(rows, key):
    """{(载体, 等多久): [编号, 去向] 的 0/1}。编号从 0 起连续。"""
    n = 1 + max(r["episode"] for r in rows)
    out = {o: np.full((n, 3), -1) for o in OPENS}
    for r in rows:
        out[r["carrier"], r["wait"]][r["episode"], SOURCES.index(r["target"])] = bool(r[key])
    assert all((v >= 0).all() for v in out.values()), "缺回合"
    return out


def gate(rows):
    """主数 ≥ 150；现成那句等 4 秒的三格，停住后还在位各占报完成的 ≥ 95%；哪格一个都没报完成就是不可判，也不过。"""
    main = int(table_of(rows, "made")[MAIN].all(1).sum())
    cells = {}
    for k in SOURCES:
        x = [r for r in rows if (r["carrier"], r["wait"], r["target"]) == (*MAIN, k)]
        n, ok = sum(r["r"] is not None for r in x), sum(r["stay"] is True for r in x)
        cells[str(k)] = {"reported": n, "stay": ok, "passed": n > 0 and 100 * ok >= GATE_STAY * n, "judged": n > 0}
    return {"main": main, "main_passed": main >= GATE_MAIN, "cells": cells, "passed": main >= GATE_MAIN and all(c["passed"] for c in cells.values())}


def predictions(rows):
    made, whole = table_of(rows, "made"), [r for r in rows if (r["carrier"], r["wait"]) == MAIN]
    rate = {o: Fraction(int(v.sum()), v.size) for o, v in made.items()}
    main, new = int(made[MAIN].all(1).sum()), int(made["new", MAIN_WAIT].all(1).sum())
    late = rate["stove", 200] - rate["stove", 20]
    g = gate(rows)["cells"]
    stay = {k: Fraction(c["stay"], c["reported"]) if c["reported"] else None for k, c in g.items()}
    text = "，".join(f"{NAMES[int(k)]} {g[k]['stay']}/{g[k]['reported']}" + (f"（{pct(v)}）" if v is not None else "") for k, v in stay.items())
    got = {r["episode"]: r["f"] is not None for r in rows if r["carrier"] == "new"}
    chain = Fraction(sum(bool(r["whole"]) for r in whole), len(whole))
    judge = lambda ok: "不可判" if ok is None else "成立" if ok else "不成立"
    P = lambda x: Fraction(x, 100)
    n_new, plate = sum(got.values()), stay["9"]
    return [("Claude 1", "主数 ≥ 160/200", f"{main}/200", judge(main >= 160)),
            ("Claude 2", "等 10 秒 − 等 1 秒，在 −6～0 个百分点之间", pts(late), judge(P(-6) <= late <= 0)),
            ("Claude 3", "停住后还在位，等 4 秒的三格都 ≥ 97%", text, judge(None if None in stay.values() else all(v >= P(97) for v in stay.values()))),
            ("Claude 4", "新说法拿起来的 ≥ 180/200，三个去向全做成 ≥ 150/200", f"拿起来 {n_new}，全做成 {new}", judge(n_new >= 180 and new >= 150)),
            ("Claude 5", "整串做成（现成那句、等 4 秒），三个去向平均 ≥ 80%", pct(chain), judge(chain >= P(80))),
            ("Astra 1", "现成那句的主数在 155～180/200", f"{main}/200", judge(155 <= main <= 180)),
            ("Astra 2", "停住后还在位，现成那句、等 4 秒、去盘子的 ≥ 90%", "没有报完成的" if plate is None else pct(plate), judge(None if plate is None else plate >= P(90))),
            ("Astra 3", "现成那句，等 10 秒 − 等 1 秒的做成率为负", pts(late), judge(late < 0)),
            ("Astra 4", "新说法在 300 步内触发 f 的 ≥ 150/200", str(n_new), judge(n_new >= 150))]


def report(rows):
    """→ 全部的数（JSON 能存）。"""
    made = table_of(rows, "made")
    start = np.arange(len(made[MAIN])) % STARTS
    triple = {f"{c}_{w}": {"all": int(v.all(1).sum()), "n": len(v), "counts": [int((v.sum(1) == j).sum()) for j in range(4)], "ci": boot(v.all(1), start)} for (c, w), v in made.items()}
    diffs = {n: {"diff": float(Fraction(int(made[a].sum()) - int(made[b].sum()), made[a].size)), "ci": boot(made[a].mean(1) - made[b].mean(1), start), "win": int((made[a] > made[b]).sum()), "lose": int((made[a] < made[b]).sum())} for n, (a, b) in DIFFS.items()}
    keys = ("arrive", "go_on", "made", "stable", "stay", "stay_free", "stay_support", "hand_off_r", "close_r", "whole", "goal_end", "stove_end")
    cells = {}
    for c, w, k in CELLS:
        x = [r for r in rows if (r["carrier"], r["wait"], r["target"]) == (c, w, k)]
        mm = [r["stay_mm"] for r in x if r["stay_mm"] is not None]
        mv = [r["reposition"] for r in x if r.get("reposition")]
        cells[f"{c}_{w}_{k}"] = {"n": len(x), "said": sum(r["said"] is not None for r in x), "reported": sum(r["r"] is not None for r in x), **{n: sum(r.get(n) is True for r in x) for n in keys}, "stay_mm": mm, "moved": sum(v["moved"] for v in mv), "stuck": sum(v["stuck"] for v in mv),
                                 "stuck_eps": [r["episode"] for r in x if r.get("reposition") and r["reposition"]["stuck"]], "stove_done": sum(r["r2"] is not None for r in x), "finish": {f: sum(r["finish"] == f for r in x) for f in sorted({r["finish"] for r in x})},
                                 "not_stay": [r["episode"] for r in x if r["r"] is not None and r["stay"] is not True]}
    opens = {}
    for c, w in OPENS:
        x = [r for r in rows if (r["carrier"], r["wait"], r["target"]) == (c, w, SOURCES[0])]
        y = [r for r in x if r["f"] is not None]
        see = lambda p, h: [sum(r[p] is not None and r[p][h] for r in y), sum(r[p] is not None for r in y), sum(r[p] is None for r in y)]      # 有的、看到的、未观测
        block = {b: [dict(r["block"], episode=r["episode"]) for r in y if r["window"] == b] for b in WINDOWS}
        opens[f"{c}_{w}"] = {"n": len(x), "f": len(y), "f_steps": [r["f"] for r in y], "no_f": [r["episode"] for r in x if r["f"] is None], "first_ok": sum(r["picked"] is not None for r in y), "all_ok": sum(r["said"] is not None for r in y), "block": block,
                             "wrong_block": {b: [q["episode"] for q in v if q["both"] and not q["touched"]] for b, v in block.items()}, "touched_passed": [r["episode"] for r in y if r["said"] is not None and r["touched"]],
                             "at10": {h: see("at10", h) for h in ("hand", "both")}, "at_end": {h: see("at_end", h) for h in ("hand", "both")}, "slip_end": [r["slip_end"] for r in y if r["said"] is not None], "slip_1cm": sum(r["slip_max"] > 0.01 for r in y),
                             "table": [r["episode"] for r in y if r["table"]], "touched": sum(r["touched"] for r in y)}
    main = [r for r in rows if (r["carrier"], r["wait"]) == MAIN]
    whole = {c: {str(k): sum(bool(r["whole"]) for r in rows if (r["carrier"], r["wait"], r["target"]) == (c, MAIN_WAIT, k)) for k in SOURCES} for c in ("stove", "new")}
    lost = [{"target": r["target"], "episode": r["episode"], "finish": r["finish"], "goal_end": r["goal_end"], "stove_end": r["stove_end"], "stuck": bool(r.get("reposition") and r["reposition"]["stuck"])} for r in main if r["made"] and not r["whole"]]
    return {"gate": gate(rows), "triple": triple, "diffs": diffs, "predictions": predictions(rows), "cells": cells, "opens": opens, "whole": whole, "whole_lost": lost, "main_missed": sorted(set(range(len(start))) - set(np.flatnonzero(made[MAIN].all(1)).tolist()))}


def lines(rep):
    T, C, O, g = hs.table, rep["cells"], rep["opens"], rep["gate"]
    name = lambda key: open_name((key.split("_")[0], int(key.split("_")[1])))
    ci = lambda v, f=pct: f"{f(v[0])}～{f(v[1])}"
    out = ["## 主数和门槛", "", f"载体是“放到炉子”、等 4 秒，同一次拿起三个去向全做成的：**{g['main']}/200**（要 ≥ {GATE_MAIN}，{'过' if g['main_passed'] else '**没过**'}）。", ""]
    out += T(["去向", "报完成", "停住后还在位", f"占比（要 ≥ {GATE_STAY}%）", "结果"], [[NAMES[int(k)], c["reported"], c["stay"], pct(c["stay"] / c["reported"]) if c["judged"] else "—", "过" if c["passed"] else "**没过**" if c["judged"] else "**不可判**"] for k, c in g["cells"].items()])
    out += [f"**门槛：{'过，可以跑第三关' if g['passed'] else '没过，停'}。**", "", "## 三个去向全做成", ""]
    out += T(["", "全做成", "95% 区间", "做成 0 / 1 / 2 / 3 个"], [[name(k), f"{v['all']}/{v['n']}（{pct(v['all'] / v['n'])}）", ci(v["ci"]), " / ".join(map(str, v["counts"]))] for k, v in rep["triple"].items()])
    out += ["## 三个差值（三个去向平均的做成率，百分点）", "", *T(["", "差", "95% 区间", "只有前者做成 / 只有后者做成"], [[k, pts(v["diff"]), ci(v["ci"], pts), f"{v['win']} / {v['lose']}"] for k, v in rep["diffs"].items()]),
            "都是估计，不做“一样好”的结论。最后一个同时改了措辞和有没有去向，不归因到其中一个。", "", "## 预测", "", *T(["", "内容", "数", "判定"], rep["predictions"]), "## 逐格", ""]
    out += T(["载体，等多久", "去向", "回合", "接到下一句", "报完成（到过）", "到达", "接续", "做成", "放稳（r+10～20）", "在位（r+41～60）", "其中手没碰碗", "其中靠着目标", "报的那步手已离开", "报的那步还发合爪"],
             [[name(k), NAMES[int(k.split("_")[2])], c["n"], c["said"], c["reported"], c["arrive"], c["go_on"], c["made"], c["stable"], c["stay"], c["stay_free"], c["stay_support"], c["hand_off_r"], c["close_r"]] for k, c in C.items()])
    out += ["在位那 20 步里碗的最大位移（毫米）：" + "；".join(f"{name(k)}、{NAMES[int(k.split('_')[2])]} {hs.spread(c['stay_mm'], '{:.3f}')}" for k, c in C.items() if c["stay_mm"]) + "。", ""]
    out += ["报了完成却不在位的编号：" + ("；".join(f"{name(k)}、{NAMES[int(k.split('_')[2])]} {c['not_stay']}" for k, c in C.items() if c["not_stay"]) or "没有") + "。", ""]
    out += ["## 拿起和等待（同一开头只计一次）", ""]
    out += T(["", "触发 f", "f：中位（范围）", "通过头一窗", "通过整段等待", "首次拦在头一窗", "中途", "末一窗", "拦下当步仍双指拿着、之前没碰外物", "放行的里碰过外物"],
             [[name(k), f"{o['f']}/{o['n']}", hs.spread(o["f_steps"]), o["first_ok"], o["all_ok"], *(len(o["block"][b]) for b in WINDOWS), "，".join(f"{WINDOWS[b]} {v}" for b, v in o["wrong_block"].items() if v) or 0, o["touched_passed"] or 0] for k, o in O.items()])
    see = lambda v: f"{v[0]}/{v[1]}" + (f"（未观测 {v[2]}）" if v[2] else "")
    out += T(["", "第 10 步手碰着碗", "第 10 步双指拿着", "说下一句那步手碰着碗", "说下一句那步双指拿着", "等待末碗在手里滑了（毫米）", "滑过 1 厘米的", "碰过桌面的编号", "碰过手以外的"],
             [[name(k), *(see(o[p][h]) for p in ("at10", "at_end") for h in ("hand", "both")), hs.spread([1000 * v for v in o["slip_end"]], "{:.1f}"), o["slip_1cm"], o["table"] or 0, o["touched"]] for k, o in O.items()])
    out += ["## 整串：放好，再打开炉子（等 4 秒的）", ""]
    out += T(["载体", *(NAMES[k] for k in SOURCES), "三个去向平均"], [[CARRIER_NAMES[c], *(f"{v[str(k)]}/200" for k in SOURCES), pct(sum(v.values()) / 600)] for c, v in rep["whole"].items()])
    four = [(k, c) for k, c in C.items() if k.split("_")[1] == str(MAIN_WAIT)]
    out += T(["载体，去向", "放好报完成", "开炉子前移位", "其中没到起始区", "卡住的编号", "开炉子报完成", "结束时碗在位", "结束时炉子开着"],
             [[f"{CARRIER_NAMES[k.split('_')[0]]}，{NAMES[int(k.split('_')[2])]}", c["reported"], c["moved"], c["stuck"], c["stuck_eps"] or "—", c["stove_done"], c["goal_end"], c["stove_end"]] for k, c in four])
    out += ["放碗做成了、整串没做成的（现成那句，等 4 秒）：" + ("；".join(f"{NAMES[x['target']]} {x['episode']} 号（{x['finish']}{'，移位卡住' if x['stuck'] else ''}{'' if x['goal_end'] else '，碗不在位'}{'' if x['stove_end'] else '，炉子没开'}）" for x in rep["whole_lost"]) or "没有") + "。", ""]
    out += ["怎么结束的：", "", *T(["格", "结束原因"], [[f"{name(k)}，{NAMES[int(k.split('_')[2])]}", "，".join(f"{f} {n}" for f, n in c["finish"].items())] for k, c in C.items()])]
    return out + [f"主数里没有全做成的编号：{rep['main_missed']}", ""]


if __name__ == "__main__":
    assert boot([1, 1, 1, 1], [0, 1, 2, 3]) == [1, 1] and pts(Fraction(-1, 40)) == "-2.5"
    print("报表自检通过（假批次上的整条管线见 tests/test_pickwait.py）")
