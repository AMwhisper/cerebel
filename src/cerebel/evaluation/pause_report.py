"""随时停、随时续 · 主实验的报表（设计见 docs/gen2/pause.md 第 7、8、10 节）。只用 numpy；数都从 pause_stats 的行里来，不看记录。

    rep = report(rows, stops)        # rows：row_of 的 4,400 行；stops：[stop_of + instr、episode]，每个编号一份
    lines(rep, rows, stops)          # Markdown 的行
"""
from collections import Counter

import numpy as np

from cerebel.evaluation import pause_design as pd
from cerebel.evaluation import pause_stats as pt
from cerebel.evaluation.handoff_stats import table

MANY = -10                                                          # 第 8 节“掉很多”：一条指令 C − A 不高于几个百分点就单列；只用来挑出来，不是判据
PAIR_NAMES = {"C-A": "停后重算 − 原样", "D-A": "不停只重算 − 原样", "C-D": "停后重算 − 不停只重算", "B-A": "停后接着做 − 原样", "C-B": "停后重算 − 停后接着做"}
mm = lambda v: 1e3 * v


def spread(v, fmt="{:.1f}"):
    """中位，90% 分位，最大。"""
    v = [x for x in v if x is not None]
    return "—" if not v else " / ".join(fmt.format(x) for x in (np.median(v), np.quantile(v, 0.9), max(v)))


def amount(name, v):
    """抽屉和物体记毫米，旋钮记度。"""
    return [np.degrees(x) for x in v] if name == pd.KNOB else [mm(x) for x in v]


def name_of(x):
    return pd.THINGS.get(x) or pd.JOINT_NAMES[x] + ("（度）" if x == pd.KNOB else "")


def groups(rows, stops, of):
    """按停的那一刻分组：每组四支各做成多少，和 A 比丢了几个、救回几个。of：stop → 组名。"""
    S = {(r["arm"], r["instr"], r["episode"]): r["success"] for r in rows}
    out = {}
    for s in stops:
        c, i = out.setdefault(of(s), Counter()), (s["instr"], s["episode"])
        c["n"] += 1
        c["table"] += s["table_only"]
        for w in pd.ARMS:
            c[w] += S[(w, *i)]
            c[f"lost_{w}"] += S[("A", *i)] and not S[(w, *i)]
            c[f"won_{w}"] += S[(w, *i)] and not S[("A", *i)]
    return {k: dict(v) for k, v in out.items()}


def resumed(rows):
    """接得怎样：比 A 多用几个任务步（两边都做成的），停末为真的那几类。"""
    F, out = {(r["arm"], r["instr"], r["episode"]): r["first"] for r in rows}, {}
    for w in pd.ARMS[1:]:
        x = [(F[(w, k, e)], F[("A", k, e)]) for k in range(pd.INSTRUCTIONS) for e in range(pd.EPISODES)]
        both = [a - b for a, b in x if a is not None and b is not None]
        out[w] = {"both": len(both), "median": float(np.median(both)) if both else None, "p10": float(np.quantile(both, 0.1)) if both else None, "p90": float(np.quantile(both, 0.9)) if both else None, "max": max(both, default=None), "min": min(both, default=None),
                  "neither": sum(a is None and b is None for a, b in x), "lost": sum(a is None and b is not None for a, b in x), "won": sum(a is not None and b is None for a, b in x)}
    ends = {w: {e: sum(r["end"] == e for r in rows if r["arm"] == w) for e in pt.END} for w in pd.PAUSED}
    return {"extra": out, "ends": ends}


def reading(T):
    """第 8 节怎么读。“掉” = 差的 95% 区间整个在 0 以下。"""
    M, down = T["main"], lambda p: T["main"][p]["ci"][1] < 0
    out = []
    if T["passed"]:
        out.append(["判据过", "平均来说停得起、接得上。建议以后用“停后重算”做“停”和“续”，由 Jingqi 定"])
    elif down("D-A"):
        out.append(["判据没过，D 也掉", "与“代价在重算”一致，但不能排除交互。看 B 行不行，另写设计"])
    elif down("B-A") and down("C-A"):
        out.append(["判据没过，掉的主要是 B 和 C", "与“代价在停”一致。看停在哪一类、手里的东西动了多少，先不接大模型"])
    else:
        out.append(["区间太宽，两边都说不死", "照实写没验出来。不加回合"])
    many = [k for k, v in M["C-A"]["each"].items() if 100 * v["diff"] <= MANY]
    if many:
        out.append([f"{'平均过了，' if T['passed'] else ''}某条指令掉很多（C − A ≤ {MANY} 点）：" + "、".join(f"#{k} {100 * M['C-A']['each'][k]['diff']:+.0f}" for k in many), "不能说每条都行。单列出来，那条先不许随便停"])
    return out


def report(rows, stops):
    T = pt.tests(rows)
    S = {(r["arm"], r["instr"], r["episode"]): r for r in rows}
    differ = [{"instr": s["instr"], "episode": s["episode"], "start": s["episode"] % pd.STARTS, "t": S[("C", s["instr"], s["episode"])]["t"], "class": s["class"], "left": s["left"], "first": {w: S[(w, s["instr"], s["episode"])]["first"] for w in pd.ARMS}, "ten": {w: S[(w, s["instr"], s["episode"])]["ten"] for w in pd.ARMS}}
              for s in stops if len({S[(w, s["instr"], s["episode"])]["success"] for w in pd.ARMS}) > 1]
    held = [h for s in stops for h in s["held"]]
    return {"tests": T, "predictions": pt.predictions(rows, {(s["instr"], s["episode"]): s for s in stops}, T), "read": reading(T), "resumed": resumed(rows),
            "stop": {"n": len(stops), "drift": spread([s["drift"] for s in stops], "{:.2f}"), "over10": sum(s["drift"] > 10 for s in stops), "still": spread([s["still"] for s in stops], "{:.0f}"), "never_still": sum(s["still"] is None for s in stops), "wide_max": spread([s["wide_max"] for s in stops], "{:.2f}"),
                     "held": len(held), "slip": spread([h["slip"] for h in held], "{:.2f}"), "after": dict(Counter(h["after"] for h in held)), "closed_touching": sum(s["class"] == "合着碰着" for s in stops)},
            "classes": groups(rows, stops, lambda s: s["class"]), "lefts": groups(rows, stops, lambda s: s["left"]), "by_instr": {k: dict(Counter(s["class"] for s in stops if s["instr"] == k)) for k in range(pd.INSTRUCTIONS)}, "differ": differ}


def lines(rep, rows, stops):
    T, out = rep["tests"], []
    pct = lambda v: "—" if v is None else f"{100 * v:+.1f}"
    ci = lambda c: "—" if c is None else f"{100 * c[0]:+.1f}～{100 * c[1]:+.1f}"
    ratio = lambda c: "不可算" if c["ratio"] is None else f"{100 * c['ratio']:.1f}%"
    row = lambda what, c: [what, c["n"], f"{c['x']} / {c['y']}", pct(c["diff"]), ci(c["ci"]), c["lost"], c["won"], ratio(c)]
    head = ["", "对数", "前者 / 后者做成", "差（百分点，11 条等权）", "95% 区间", "后者成、前者没成", "前者成、后者没成", "丢掉的比例（除以后者成的）"]
    out += ["## 判据：停后重算 − 原样，区间下界要高于 −5", "", *table(head, [row(PAIR_NAMES["C-A"], T["main"]["C-A"])]), f"**{'过' if T['passed'] else '没过'}。**过了也不自动改流程，由 Jingqi 定。", ""]
    out += ["## 另外几个差（只描述）", "", *table(head, [*(row(PAIR_NAMES[p], T["main"][p]) for p in ("D-A", "C-D", "B-A", "C-B")), row("停后重算 − 停后接着做，只算还有剩下的动作的", T["left"])]),
            f"交互 (C − B) − (D − A)：{pct(T['interaction']['diff'])}（{ci(T['interaction']['ci'])}）。得失看上面 C − B 和 D − A 两行。", ""]
    out += ["## 每条指令", "", "差的括号里：丢了几个 / 救回几个。", ""]
    M = T["main"]
    cell = lambda c: f"{pct(c['diff'])}（{c['lost']} / {c['won']}）"
    out += table(["指令", *(pd.ARM_NAMES[w] for w in pd.ARMS), "C − A", "D − A", "C − D", "B − A", "C − B"],
                 [[f"#{k} {pd.SHORT[k]}", M["C-A"]["each"][k]["y"], M["B-A"]["each"][k]["x"], M["C-A"]["each"][k]["x"], M["D-A"]["each"][k]["x"], *(cell(M[p]["each"][k]) for p in PAIR_NAMES)] for k in range(pd.INSTRUCTIONS)]
                 + [["合计", M["C-A"]["y"], M["B-A"]["x"], M["C-A"]["x"], M["D-A"]["x"], *(cell(M[p]) for p in PAIR_NAMES)]])
    out += ["每条指令的区间（同一批抽样）、McNemar p、按起点聚类的翻转 p。只描述，没有做多重比较校正。", ""]
    p3 = lambda c: f"{ci(c['ci'])}；{c['p_mcnemar']:.3f}；{c['p_flip']:.3f}"
    out += table(["指令", *PAIR_NAMES], [[f"#{k}", *(p3(M[p]["each"][k]) for p in PAIR_NAMES)] for k in range(pd.INSTRUCTIONS)])
    out += ["## 副口径（连续 10 步）和敏感性", "", *table(head, [*(row("连续 10 步：" + PAIR_NAMES[p], T["ten"][p]) for p in PAIR_NAMES), row("主口径，停末已经为真的全算失败：C − A", T["strict"]), row("主口径，去掉 #4：C − A（10 条等权）", T["no4"])]),
            f"连续 10 步的交互：{pct(T['ten_interaction']['diff'])}（{ci(T['ten_interaction']['ci'])}）。同一条线（下界 > −5）放在副口径上：{'过' if T['ten_passed'] else '没过'}；放在“停末为真算失败”上：{'过' if 100 * T['strict']['ci'][0] > pd.MARGIN else '没过'}；去掉 #4：{'过' if 100 * T['no4']['ci'][0] > pd.MARGIN else '没过'}。", ""]
    out += ["## 预测", "", *table(["", "内容", "数", "判定"], rep["predictions"]), "## 按设计第 8 节怎么读", "", *table(["看到什么", "怎么读"], rep["read"])]
    # 停
    x = rep["stop"]
    out += ["## 停得怎样（B、C 相同，每个编号一份）", "", "以第 t 步结束为参照。三个数是中位 / 90% 分位 / 最大。", ""]
    out += table(["", "数"], [["编号", x["n"]], ["手心最远偏了多少（毫米）", f"{x['drift']}；超过 10 毫米的 {x['over10']} 个"], ["第几步起一直慢于 1 厘米/秒", f"{x['still']}；80 步都没静下来的 {x['never_still']} 个"], ["两指开度最多变了多少（毫米）", x["wide_max"]],
                              ["停在“合着碰着”的", x["closed_touching"]], ["其中两指都碰着同一个能动的物体（当作手里有东西）", x["held"]], ["它相对手最多动了多少（毫米）", x["slip"]], ["停末第 80 步它和手的接触", "，".join(f"{k} {v}" for k, v in x["after"].items()) or "没有"]])
    out += ["“两指还都碰着” = 没掉；“手已经不碰它” = 脱手；只剩一边碰着的记未知。", ""]
    # 接
    R = rep["resumed"]
    out += ["## 接得怎样", "", "比 A 多用几个任务步，只算两边都做成的。", ""]
    f0 = lambda v: "—" if v is None else f"{v:+.0f}"
    out += table(["", "两边都做成", "中位", "10%～90% 分位", "最少～最多", "只有 A 做成", "只有这支做成", "两边都没做成"], [[pd.ARM_NAMES[w], v["both"], f0(v["median"]), f"{f0(v['p10'])}～{f0(v['p90'])}", f"{f0(v['min'])}～{f0(v['max'])}", v["lost"], v["won"], v["neither"]] for w, v in R["extra"].items()])
    out += table(["停末的谓词", *(pd.ARM_NAMES[w] for w in pd.PAUSED)], [[e, *(R["ends"][w][e] for w in pd.PAUSED)] for e in pt.END])
    # 停在什么时候
    out += ["## 停在什么时候（只描述）", "", "“丢掉”和“救回”都对 A。合着碰着不等于拿稳。", ""]
    cols = ["", "编号", *(pd.ARM_NAMES[w] for w in pd.ARMS), "C 丢掉 / 救回", "C 丢掉的比例", "B 丢掉 / 救回", "D 丢掉 / 救回"]
    line = lambda name, c: [name, c["n"], *(c[w] for w in pd.ARMS), f"{c['lost_C']} / {c['won_C']}", f"{100 * c['lost_C'] / c['A']:.1f}%" if c["A"] else "不可算", f"{c['lost_B']} / {c['won_B']}", f"{c['lost_D']} / {c['won_D']}"]
    out += table(cols, [line(c, rep["classes"][c]) for c in pt.CLASSES if c in rep["classes"]])
    out += ["只碰着桌面的（算在“没碰”里）：" + ("，".join(f"{c} {rep['classes'][c]['table']}" for c in pt.CLASSES if rep["classes"].get(c, {}).get("table")) or "没有") + "。", ""]
    out += table(["剩下几个动作", *cols[1:]], [line(n, rep["lefts"][n]) for n in range(pd.CHUNK) if n in rep["lefts"]])
    out += table(["指令", *pt.CLASSES], [[f"#{k} {pd.SHORT[k]}", *(v.get(c, 0) for c in pt.CLASSES)] for k, v in rep["by_instr"].items()])
    # 碰动了什么
    out += ["## 碰动了什么", "", "停的 80 步里最多动了多少（以第 t 步结束为参照；中位 / 90% 分位 / 最大，毫米，旋钮是度）：", ""]
    by = {k: [s for s in stops if s["instr"] == k] for k in range(pd.INSTRUCTIONS)}
    under = lambda k: "固定的或桌面" if pd.WORK[k][1] is None else name_of(pd.WORK[k][1])
    out += table(["指令", "被操作的", "动了", "垫在下面的", "动了", "旁边的里动得最多的那个"], [[f"#{k}", name_of(pd.WORK[k][0]), spread(amount(pd.WORK[k][0], [s["work_pause"] for s in v]), "{:.2f}"), under(k), "—" if pd.WORK[k][1] is None else spread(amount(pd.WORK[k][1], [s["under_pause"] for s in v]), "{:.2f}"),
                                                                                                spread([mm(max(s["others_pause"].values())) for s in v], "{:.2f}")] for k, v in by.items()])
    out += ["从起点到整回合结束，垫在下面的动了多少（毫米）：", ""]
    of = lambda w, k: [r for r in rows if r["arm"] == w and r["instr"] == k]
    out += table(["指令", "是什么", *(pd.ARM_NAMES[w] for w in pd.ARMS)], [[f"#{k}", under(k), *(spread(amount(pd.WORK[k][1], [r["under"] for r in of(w, k)])) for w in pd.ARMS)] for k in range(pd.INSTRUCTIONS) if pd.WORK[k][1] is not None])
    out += ["从起点到整回合结束，旁边不相干的物体里动得最多的那个（毫米；括号里是超过 1 厘米的回合数）：", ""]
    far = lambda x: [mm(max(r["others"].values())) for r in x]
    out += table(["指令", *(pd.ARM_NAMES[w] for w in pd.ARMS)], [[f"#{k}", *(f"{spread(v)}（{sum(y > 10 for y in v)}）" for w in pd.ARMS for v in [far(of(w, k))])] for k in range(pd.INSTRUCTIONS)])
    show = lambda d, w: "—" if d["first"][w] is None else f"{d['first'][w]}{'' if d['ten'][w] else '*'}"
    out += [f"## 四支结局不全相同的，逐个列（{len(rep['differ'])} 个编号；数是首次成立的任务步；— = 没做成；* = 成立过，没有连续满 10 步）", "",
            *table(["指令", "编号", "起点", "t", "停在", "剩几个", *(pd.ARM_NAMES[w] for w in pd.ARMS)], [[f"#{d['instr']}", d["episode"], d["start"], d["t"], d["class"], d["left"], *(show(d, w) for w in pd.ARMS)] for d in rep["differ"]])]
    return out


if __name__ == "__main__":
    assert spread([]) == "—" and spread([1, 2, 3], "{:.0f}") == "2 / 3 / 3" and [p.split("-") for p in PAIR_NAMES] == [list(p) for p in pt.PAIRS]
    print("报表自检通过（假批次上的整条管线见 tests/test_pause.py）")
