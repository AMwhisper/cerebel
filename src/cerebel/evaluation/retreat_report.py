"""放完先抬手，再移位：各张表（设计见 docs/gen2/retreat.md 第 7、8 节）。只用 numpy。

rows = [retreat_stats.row_of(rec) …]，每行可以另有 clear_level、clear_hit（左指、右指的最低处比碗沿高几厘米，离线算的，只用来解释）。
"""
import numpy as np

from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import retreat_stats as rt
from cerebel.evaluation.redirect_design import NAMES
from cerebel.evaluation.retreat_design import ARMS, CABINET, FULL_N, HALF_N, INSERT, MARGIN, OTHERS, WAY_NAMES

HAND = {"finger_l": "左指", "finger_r": "右指", "palm": "手掌"}
TRIO = {"retreat-as_is": "退开 − 原样", "wait-as_is": "多等 − 原样", "retreat-wait": "退开 − 多等"}
arm_name = lambda w, k: f"{NAMES[k]}，{WAY_NAMES[w]}"
eps = lambda v: str(v) if v else "—"


def report(rows):
    """→ 全部的数（JSON 能存）。"""
    T = rt.tests(rows)
    cells = {}
    for w, k, n in ARMS:
        x = [r for r in rows if r["way"] == w and r["target"] == k]
        num = lambda f: sum(bool(f(r)) for r in x)
        got = lambda f: [r["episode"] for r in x if f(r)]
        cells[f"{w}_{k}"] = {"n": len(x), "reached": num(lambda r: r["s"] is not None), "gone": got(lambda r: r["here"] is False), "outside": num(lambda r: r["outside"]), "apply": num(lambda r: r["apply"]), "gave_up": got(lambda r: r["finish"] == rt.GAVE_UP),
                             "lost_insert": got(lambda r: r["lost"] and r["where"] == "插"), "lost_move": got(lambda r: r["lost"] and r["where"] != "插"), "brief": got(lambda r: r["brief"]), "lost_stove": got(lambda r: r["stove_lost"]),
                             "touch_move": num(lambda r: r.get("touch_move")), "touch_apply": num(lambda r: r["apply"] and r["touch_move"]), "touch_lost": num(lambda r: r["lost"] and r["touch_move"]), "touch_level": num(lambda r: r.get("touch_level")),
                             "stuck": got(lambda r: r["stuck"]), "limit": {str(r["episode"]): r["limit"] for r in x if r["limit"]}, "goal_end": num(lambda r: r["goal_end"]), "stove_end": num(lambda r: r["stove_end"]), "whole": num(lambda r: r["whole"]),
                             "finish": {f: sum(r["finish"] == f for r in x) for f in sorted({r["finish"] for r in x})}}
    by = {(r["way"], r["target"], r["episode"]): r for r in rows}
    differ = [{"target": k, "episode": e, "pair": f"{a}-{b}", a: rt.why(by[a, k, e]), b: rt.why(by[b, k, e]), "win": by[a, k, e]["whole"]} for a, b, ks, n in (("retreat", "as_is", (CABINET,), FULL_N), ("retreat", "as_is", OTHERS, HALF_N), ("retreat", "wait", (CABINET,), HALF_N), ("wait", "as_is", (CABINET,), HALF_N)) for k in ks for e in range(n) if by[a, k, e]["whole"] != by[b, k, e]["whole"]]
    return {"tests": T, "predictions": rt.predictions(rows, T), "cells": cells, "differ": differ, "read": read(T, cells)}


def read(T, C):
    """按设计第 8 节的表，看到什么、怎么读。"""
    one, two, vs = T["one"]["passed"], T["two"]["passed"], T["trio"]["retreat-wait"]["whole"]
    out = [("两条判据都过", "支持“移位前先抬手”整体值得。建议写进规则，由 Jingqi 定")] if one and two else []
    if vs["ci"][0] > 0:
        out.append(("退开 − 多等，整串做成率差的区间在 0 以上", "支持在相同时长下加上撤动作和未达交还规则有净收益。另看“丢在移位”率差"))
    elif vs["ci"][1] < 0:
        out.append(("退开 − 多等，整串做成率差的区间在 0 以下", "多等的整串表现较好，先查未达交还和新增失败，再讨论是否采用"))
    else:
        out.append(("退开 − 多等，整串做成率差的区间含 0", "区分不了两者的整串收益。多等 − 原样不显著也不足以把改善全归给抬手"))
    lost = T["lost"]
    if lost["a"] < lost["b"] and not one:
        out.append(("丢在移位的少了，第 1 条却没过", "可能是区间太宽，也可能别处多丢了。逐个列，不加回合"))
    if not two:
        out.append(("第 2 条没过", "看炉子、盘子上是不是抬手带动了碗。不采用"))
    a, b = C[f"retreat_{CABINET}"], C[f"as_is_{CABINET}"]
    out.append((f"还丢不丢：柜顶退开 {lost['a']} 个，原样 {lost['b']} 个", "还是丢不少的话，看碰上那一步手指比碗沿高多少：抬得不够，或者原因不对。停，不接着调高度"))
    out.append((f"没退开和移位卡住：柜顶退开 {len(a['gave_up'])} + {len(a['stuck'])} 个，原样卡住 {len(b['stuck'])} 个", "变多的话，往上抬会把手伸到不利的姿势。要换方向，另写设计"))
    return out


def lines(rep, rows):
    T, C, t = rep["tests"], rep["cells"], hs.table
    ci = lambda c: "—" if c["ci"] is None else f"{rt.pts(c['ci'][0])}～{rt.pts(c['ci'][1])}"
    p = lambda v: "—" if v is None else f"{v:.4f}"
    diff = lambda c: "—" if c["diff"] is None else rt.pts(c["diff"])
    out = ["## 两条判据（整串做成，退开 − 原样，同编号配对）", ""]
    out += t(["", "对数", "退开 / 原样", "差（百分点）", "95% 区间", "只有退开做成 / 只有原样做成", "整簇翻转 p", "McNemar p（参考）", "要求", "结果"],
             [["1. 柜顶", T["one"]["n"], f"{T['one']['a']} / {T['one']['b']}", diff(T["one"]), ci(T["one"]), f"{T['one']['win']} / {T['one']['lose']}", p(T["one"]["p_flip"]), p(T["one"]["p_mcnemar"]), "下界 > 0", "过" if T["one"]["passed"] else "**没过**"],
              ["2. 炉子、盘子合起来", T["two"]["n"], f"{T['two']['a']} / {T['two']['b']}", diff(T["two"]), ci(T["two"]), f"{T['two']['win']} / {T['two']['lose']}", p(T["two"]["p_flip"]), "—", f"下界 > {MARGIN}", "过" if T["two"]["passed"] else "**没过**"],
              *([f"其中{NAMES[int(k)]}", v["whole"]["n"], f"{v['whole']['a']} / {v['whole']['b']}", diff(v["whole"]), ci(v["whole"]), f"{v['whole']['win']} / {v['whole']['lose']}", p(v["whole"]["p_flip"]), p(v["whole"]["p_mcnemar"]), "不设", "只列数"] for k, v in T["each"].items())])
    both = T["one"]["passed"] and T["two"]["passed"]
    out += [f"**{'两条都过：支持写进规则，由 Jingqi 定。过了也不自动改' if both else '没有两条都过：不建议写进规则'}。**", "", "## 是不是抬手的功劳（柜顶前 200 对，不设门槛）", ""]
    out += t(["", "整串做成", "差（百分点）", "95% 区间", "只有前者 / 只有后者", "整簇翻转 p", "丢在移位（适用的对）", "差（百分点，负 = 丢得更少）", "95% 区间", "只有前者丢 / 只有后者丢"],
             [[TRIO[k], f"{v['whole']['a']} / {v['whole']['b']}", diff(v["whole"]), ci(v["whole"]), f"{v['whole']['win']} / {v['whole']['lose']}", p(v["whole"]["p_flip"]), f"{v['lost']['a']} / {v['lost']['b']}（{v['lost']['n']} 对）", diff(v["lost"]), ci(v["lost"]), f"{v['lost']['win']} / {v['lost']['lose']}"] for k, v in T["trio"].items()])
    L = T["lost"]
    out += [f"柜顶 400 对里，丢在移位（含插的那段）适用 {L['n']} 对：退开 {L['a']}，原样 {L['b']}，差 {diff(L)}（{ci(L)}），只有退开丢 {L['win']}，只有原样丢 {L['lose']}。",
            "炉子、盘子上：" + "；".join(f"{NAMES[int(k)]} 适用 {v['lost']['n']} 对，退开 {v['lost']['a']}，原样 {v['lost']['b']}" for k, v in T["each"].items()) + "。", "", "## 预测", "", *t(["", "内容", "数", "判定"], rep["predictions"]), "## 按设计第 8 节怎么读", "", *t(["看到什么", "怎么读"], rep["read"])]
    out += ["## 逐支", ""]
    out += t(["", "回合", "走到停满", "停满时碗已不在", "要移位", "适用（在位而且要移位）", "没退开", "丢在插的那段", "丢在移位", "短暂变假又恢复", "丢在开炉子", "移位里手碰过碗", "移位卡住", "到上限（在哪一段）", "整串做成"],
             [[arm_name(w, k), c["n"], c["reached"], len(c["gone"]), c["outside"], c["apply"], len(c["gave_up"]) if w == "retreat" else "—", len(c["lost_insert"]) if w != "as_is" else "—", len(c["lost_move"]), len(c["brief"]), len(c["lost_stove"]), c["touch_move"], len(c["stuck"]), "，".join(f"{e} 号{v}" for e, v in c["limit"].items()) or 0, c["whole"]]
              for w, k, _ in ARMS for c in [C[f"{w}_{k}"]]])
    for key, what in (("gone", "停满时碗已经不在位"), ("gave_up", "没退开"), ("lost_insert", "丢在插的那段"), ("lost_move", "丢在移位"), ("brief", "短暂变假又恢复"), ("lost_stove", "丢在开炉子"), ("stuck", "移位卡住")):
        got = [f"{arm_name(w, k)} {C[f'{w}_{k}'][key]}" for w, k, _ in ARMS if C[f"{w}_{k}"][key]]
        out += [f"{what}的编号：{'；'.join(got) or '没有'}。", ""]
    lost = [r for r in rows if r["lost"]]
    out += ["丢了的，最后一次由真变假在哪一步（由真变假不足以证明是手碰的，手碰没碰过另列）：", ""]
    clear = lambda v: "—" if v is None else f"{v[0]:+.1f} / {v[1]:+.1f}"
    out += t(["支", "编号", "起点", "在哪", "停满后第几步", "碗低了（厘米）", "插的时候手碰碗几步", "移位里手碰碗几步", "平移前左 / 右指比碗沿高（厘米）", "平移后第一次碰上时左 / 右指比碗沿高"],
             [[arm_name(r["way"], r["target"]), r["episode"], r["start"], rt.WHERE[r["where"]], r["turn"] - r["s"], f"{r['drop']:.1f}", r["touch_insert"], r["touch_move"], clear(r.get("clear_level")), clear(r.get("clear_hit"))] for r in lost]) if lost else ["没有。", ""]
    # 移位
    M = {(w, k): [r for r in rows if r["way"] == w and r["target"] == k and r["outside"]] for w, k, _ in ARMS}
    out += ["## 插的 20 步", "", "中位（最小～最大）：", ""]
    body = []
    for (w, k), x in M.items():
        y = [r["insert_info"] for r in x if r["insert_info"]]
        if w != "as_is":
            v = lambda f, s="{:.1f}": hs.spread([f(i) for i in y], s)
            body.append([arm_name(w, k), len(y), *(v(lambda i, n=n: i["up"][n], "{:.2f}") for n in (5, 10, 20)), v(lambda i: i["drift"]), v(lambda i: i["turn"]), v(lambda i: i["bowl_up"]), v(lambda i: i["bowl_push"]), v(lambda i: i["bowl_turn"]), f"{sum(i['tilt'][1] > i['tilt'][0] + 1 for i in y)}", v(lambda i: i["touch"], "{:.0f}"), sum(i["still"] for i in y)])
    out += t(["", "插满的", "第 5 步升了（厘米）", "第 10 步", "第 20 步", "手水平最多漂（毫米）", "手最多转（度）", "碗最多被带起（毫米）", "碗最多被推动（毫米）", "碗最多转（度）", "插完比停满时更歪 1 度以上的", f"{INSERT} 步里手碰碗几步", "最后 10 步碗静的"], body)
    out += ["## 开始平移之前，手指的最低处比碗沿高多少（厘米，离线算，只用来解释）", ""]
    body = []
    for (w, k), x in M.items():
        y = [r for r in x if r.get("clear_level")]
        hi, lo = [r for r in y if r["clear_level"][0] > 0], [r for r in y if r["clear_level"][0] <= 0]
        hits = [r["clear_hit"][0] for r in x if r.get("clear_hit")]
        body.append([arm_name(w, k), len(y), *(hs.spread([r["clear_level"][i] for r in y], "{:+.1f}") for i in (0, 1)), f"{len(hi)}：碰过 {sum(r['touch_level'] > 0 for r in hi)}，丢了 {sum(bool(r['lost']) for r in hi)}", f"{len(lo)}：碰过 {sum(r['touch_level'] > 0 for r in lo)}，丢了 {sum(bool(r['lost']) for r in lo)}", hs.spread(hits, "{:+.1f}")])
    out += t(["", "有平移的", "左指：中位（范围）", "右指", "左指高过碗沿的（碰 = 平移那一相）", "左指没高过的", "平移后第一次碰上时左指"], body)
    out += ["移位里碰过碗的是手的哪一部分：" + "；".join(f"{arm_name(w, k)} " + ("、".join(f"{HAND[h]} {n}" for h in HAND if (n := sum(h in r["who"] for r in x))) or "没有") for (w, k), x in M.items()) + "。", ""]
    out += ["## 关节", "", "关节 4 越过 −0.467（肘伸直）算到了外侧；只看停满到移位走完。限位的反力单位是牛·米。", ""]
    lim = lambda x, j, side: f"{sum(r['limits'][j][side][0] > 0 for r in x)}（最大 {max((r['limits'][j][side][1] for r in x), default=0):.0f}）"
    out += t(["", "要移位的", "停满时已在外侧", "插完时在外侧", "途中越到外侧的", "其中又回来的", "移完还在外侧", "关节 4 最大（弧度）", "关节 4 顶过上限", "关节 6 顶过下限", "关节 6 顶过上限"],
             [[arm_name(w, k), len(x), sum(r["q4"]["out_s"] for r in x), sum(r["q4"]["out_after"] for r in x) if w != "as_is" else "—", sum(r["q4"]["went"] > 0 for r in x), sum(r["q4"]["went"] > 0 and not r["q4"]["out_end"] for r in x), sum(r["q4"]["out_end"] for r in x), f"{max((r['q4']['max'] for r in x), default=float('nan')):.2f}", lim(x, "4", "high"), lim(x, "6", "low"), lim(x, "6", "high")] for (w, k), x in M.items()])
    out += ["## 结局不同的，逐个列", ""]
    for pair, name in TRIO.items():
        a, b = pair.split("-")
        x = [d for d in rep["differ"] if d["pair"] == pair]
        out += [f"{name}（{'柜顶 400 对，炉子、盘子各 200 对' if pair == 'retreat-as_is' else '柜顶前 200 对'}）：{len(x)} 个", ""] + (t(["去向", "编号", WAY_NAMES[a], WAY_NAMES[b]], [[NAMES[d["target"]], d["episode"], d[a], d[b]] for d in x]) if x else [])
    out += ["## 怎么结束的", "", *t(["", "结束原因"], [[arm_name(w, k), "，".join(f"{f} {n}" for f, n in C[f"{w}_{k}"]["finish"].items())] for w, k, _ in ARMS])]
    return out


if __name__ == "__main__":
    assert np.isfinite(MARGIN) and len(TRIO) == 3 and eps([]) == "—"
    print("报表自检通过（假批次上的整条管线见 tests/test_retreat.py）")
