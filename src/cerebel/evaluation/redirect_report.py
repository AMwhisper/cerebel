"""提起碗后换去向 · 正式批（B2）的报表：逐回合的诊断、逐格的表、成对结果、分层、预测判定（口径见 docs/gen2/redirect.md "B2：批准与报表口径"，跑之前写死）。只用 numpy，只读逐步记录。

三项分数和触发在 redirect_stats.row_of；这里只加诊断，不改任何得分。记号：f 触发步，start 第二句下达的步（O 就是 f），r 报完成的步，末步 = r，没报就是预算末 start+240。
时刻（times）   从 start 数起，只看 start+1 … 末步；实际总步从回合开头数到末步
  goal<k>      第 k 个目标的谓词第一次为真（不要求连续）      free  第一个整步没有手指或手掌碰碗的步      support  从 free 起，碗第一次碰着本支目标支撑的步
事件（events）  从 f 数起，H 的等待算在内
  air          f … 末步里，整步手没碰碗、碗也没碰任何别的东西      air_back  其中后来又"拿着"、中间没碰外物的
  retouch      f … 末步里，离手之后又有任何一步手碰着碗
  one_sided    单侧夹起（place_labels.one_sided_segments，补充乙）：段与 f+1 … 末步有重叠；记段的第一步，可能 ≤ 0
  drop、drop_a 全合脱手并掉落（place_labels.hold_segments 的 event、event_a），脱手步在 f+1 … 末步；脱手后不足 10 步的另记 *_unknown
  other        f+1 … 末步里，碗碰过手以外、又不是本支目标支撑的刚体；other_what 是哪几类
盘子（plate）   每段里盘心离这一段首帧的最大距离（世界系，米）：f … r，r+10 … r+20；只算报了完成的
滑动（slip）    手坐标系里碗心在第 f+20 步和第 f 步的距离（只有 H）
"""
from fractions import Fraction

import numpy as np

from cerebel.evaluation import place_labels as pl
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation.handoff_stats import spread, table
from cerebel.evaluation.redirect_design import BRANCHES, BUDGET, CI_SEED, DRAWS, NAMES, SOURCES, STABLE_FROM, STABLE_TO, SUPPORT, WAIT

SLIP = 0.01                                                         # 事后加的诊断：碗在手里滑过多少米分组
EVENTS = {"air": "空中离手", "air_back": "其中又拿着", "one_sided": "单侧夹起", "drop": "全合脱手并掉落", "drop_a": "同左，补充甲", "retouch": "重新接触", "other": "触及非目标支撑"}
SCORES = {"arrive": "到达", "go_on": "接续", "made": "做成", "made_strict": "严格做成", "stable": "放稳", "made_stable": "做成且放稳"}
TRIPLES = {"made": "全做成（主数）", "arrive": "全到达", "made_stable": "全做成且全放稳", "made_strict": "全做成，严格口径"}
WAYS = {"I": "立即说", "H": "等待后说"}
CELLS = [(s, b) for s in SOURCES for b in BRANCHES]


def cell_name(s, b):
    k = int(b[1:]) if b != "O" else s
    return f"#{s} · " + ("原样" if b == "O" else f"{'立即' if b[0] == 'I' else '停后'}{'重说' if k == s else '改口'}" + ("" if k == s else f" #{k}"))


# ======================================================================
# 一个回合的诊断
# ======================================================================
def first(ok, a, b):
    """第 a … b 步里 ok 第一次为真的步（ok[0] 是第 1 步），没有为 None。"""
    hit = np.flatnonzero(np.asarray(ok, bool)[a - 1:b])
    return a + int(hit[0]) if len(hit) else None


def detail(rec, row):
    """row = redirect_stats.row_of(rec)。没触发的返回 None。"""
    f, r, k, b = row["f"], row["r"], row["target"], row["branch"]
    if f is None:
        return None
    start = f + (WAIT if b[0] == "H" else 0)
    end = r if r is not None else start + BUDGET
    if end > len(rec["action_cmd"]):
        raise ValueError("记录没有录到末步")
    t, since = rs.touch(rec), lambda x, zero: None if x is None else x - zero
    free = first(~t["hand"], start + 1, end)
    sup = first(rs.supported(rec, k), free, end) if free else None
    out = {"times": {**{f"goal{j}": since(first(rec[f"pred{j}"], start + 1, end), start) for j in SOURCES}, "free": since(free, start), "support": since(sup, start), "r": since(r, start), "total": end}}
    # 事件
    air, off = first(~t["hand"] & ~t["other"], f, end), first(~t["hand"], f, end)
    back = [u for u, _, hit in rs.repicks(t, f, end) if not hit]
    segs = [s for s in pl.hold_segments(rec) if s["u"] is not None and f < s["u"] <= end and s["release"] == "close"]
    side = [s["t0"] for s in pl.one_sided_segments(rec) if s["t0"] <= end and (s["u"] is None or s["u"] - 1 > f)]
    kind, name = SUPPORT[k]
    cls, key = np.asarray(rec["contact_class"], str), np.asarray(rec["contact_class" if kind == "class" else "contact_bodies"], str)
    away = ~np.isin(cls, rs.HANDS) & (key != name)
    when = lambda key: next((s["u"] for s in segs if s[key] is True), None)
    out["events"] = {k_: since(v, f) for k_, v in {"air": air, "air_back": back[0] if back else None, "retouch": first(t["hand"], off + 1, end) if off else None, "one_sided": min(side) if side else None,
                                                   "drop": when("event"), "drop_a": when("event_a"), "other": first(rs.bits(rec, away).any(1), f + 1, end)}.items()}
    out["unknown"] = {"drop": any(s["event"] is None for s in segs), "drop_a": any(s["event_a"] is None for s in segs)}
    out["other_what"] = sorted({str(cls[i]) for i in np.flatnonzero(away) if rec["contact_mask"][f:end, i].any()})
    # 盘子、碗在手里的滑动、等待段
    if r is not None:
        p = np.asarray(rec["state_obj_pos"])[:, rec["meta"]["state_objects"].index("plate_1")]
        far = lambda a, z: float(np.linalg.norm(p[a:z + 1] - p[a], axis=1).max())
        out["plate"] = [far(f, r), far(r + STABLE_FROM, r + STABLE_TO)]
    if b[0] == "H":
        g, e = rs.in_hand(rec), np.asarray(rec["state_eef_pos"])
        out["slip"] = float(np.linalg.norm(g[start] - g[f]))
        out["wait"] = {"speed": [20 * float(np.linalg.norm(e[n] - e[n - 1])) for n in range(start - 4, start + 1)], "off": float(np.linalg.norm(e[start] - e[f])), "grip": float(np.asarray(rec["gripper_action"])[start - 1].flat[0])}
    return out


# ======================================================================
# 汇总
# ======================================================================
def rate_ci(v, start):
    """一格的比例和 95% 区间：按起点整簇重抽，与主数用同一批抽样。"""
    u = np.unique(start)
    pick = np.random.default_rng(CI_SEED).integers(0, len(u), (DRAWS, len(u)))
    tot, cnt = np.array([np.sum(np.asarray(v, float)[start == a]) for a in u]), np.array([np.sum(start == a) for a in u])
    return [float(q) for q in np.quantile(tot[pick].sum(1) / cnt[pick].sum(1), [0.025, 0.975])]


def pairs_of(s):
    """一个来源的 6 对：（前项, 后项）。"""
    other = [k for k in SOURCES if k != s]
    return [(f"I{s}", "O"), (f"H{s}", f"I{s}"), *((f"I{k}", f"I{s}") for k in other), *((f"H{k}", f"H{s}") for k in other)]


def predictions(rows):
    """Claude 2～5、Astra 1～3 → [(谁, 内容, 数, 判定)]。点估计用整数算，不四舍五入。各格回合数相同，所以等权平均就是合起来的比例。"""
    made = {(r["source"], r["branch"], r["episode"]): bool(r["made"]) for r in rows}
    eps = sorted({r["episode"] for r in rows})
    n = len(eps)
    assert len(made) == len(CELLS) * n, "各格回合数不同"
    cell = lambda s, b: sum(made[s, b, e] for e in eps)
    again = lambda w: Fraction(sum(cell(s, f"{w}{s}") for s in SOURCES), 3 * n)
    change = lambda w: Fraction(sum(cell(s, f"{w}{k}") for s in SOURCES for k in SOURCES if k != s), 6 * n)
    triple = lambda w: Fraction(sum(all(made[s, f"{w}{k}", e] for k in SOURCES) for s in SOURCES for e in eps), 3 * n)
    both = {(w, s): Fraction(sum(made[s, f"{w}1", e] and made[s, f"{w}9", e] for e in eps), n) for w in "IH" for s in (1, 9)}
    pc, pt = lambda x: f"{100 * float(x):.1f}%", lambda x: f"{100 * float(x):+.1f}"
    say = lambda ok: "成立" if ok else "不成立"
    c2, c4, a2 = change("I") - again("I"), again("H") - again("I"), change("H") - again("H")
    six = {(s, k): Fraction(cell(s, f"I{k}"), n) for s in SOURCES for k in SOURCES if k != s}
    low = min(six, key=six.get)
    P = lambda x: Fraction(x, 100)
    order = all(both["I", s] > both["H", s] for s in (1, 9))
    narrow, wide = order and all(both["I", s] > P(50) for s in (1, 9)), order and all(v > P(50) for v in both.values())
    return [("Claude 2", "立即改口的代价在 −8～+3 个百分点之间", pt(c2), say(P(-8) <= c2 <= P(3))),
            ("Claude 3", "立即说：三个去向都做成 ≥ 75%", pc(triple("I")), say(triple("I") >= P(75))),
            ("Claude 4", "停后重说 − 立即重说在 −20～+2 之间", pt(c4), say(P(-20) <= c4 <= P(2))),
            ("Claude 5", "六种立即改口，每种都 ≥ 80%", f"最低 {pc(six[low])}（来源 #{low[0]}，改口 #{low[1]}）；" + "、".join(f"#{s}→#{k} {pc(v)}" for (s, k), v in six.items()), say(all(v >= P(80) for v in six.values()))),
            ("Astra 1", "I 三去向全做成超过 60%，H 低于 I", f"I {pc(triple('I'))}，H {pc(triple('H'))}", say(triple("I") > P(60) and triple("H") < triple("I"))),
            ("Astra 2", "等待后改口 − 等待后重说为负，绝对值小于 20", pt(a2), say(P(-20) < a2 < 0)),
            ("Astra 3", "#1、#9 之间重说和改口两支都做成：都超过 50%，立即高于等待后", "；".join(f"来源 #{s} 立即 {pc(both['I', s])}、等待后 {pc(both['H', s])}" for s in (1, 9)), say(wide) if narrow == wide else "不可判（两种读法不一致）")]


def report(rows):
    """rows：每个回合 dict(row_of(rec), detail=detail(rec, row))。→ 全部的数（JSON 能存）。"""
    at = lambda s, b: [r for r in rows if (r["source"], r["branch"]) == (s, b)]
    out = {"summary": rs.summary(rows), "predictions": predictions(rows)}
    out["triples"] = {w: {k: rs.boot(rs.groups(rows, k), lambda v, w=w: v[w + "三"]) for k in TRIPLES} for w in WAYS}
    out["o_report"] = {str(s): {"n": len(at(s, "O")), "reported": sum(r["reported"] is not None for r in at(s, "O")), "not_forked": sum(r["reported"] is not None and r["f"] is None for r in at(s, "O"))} for s in SOURCES}
    out["pairs"] = []
    val = {(s, b): {r["episode"]: r["made"] for r in at(s, b)} for s, b in CELLS}
    for s in SOURCES:
        for a, b in pairs_of(s):
            e = sorted(val[s, a])
            out["pairs"].append({"source": s, "a": a, "b": b, **rs.pair([val[s, a][i] for i in e], [val[s, b][i] for i in e], [i % 50 for i in e])})
    out["cells"] = {}
    for s, b in CELLS:
        x = at(s, b)
        y = [r for r in x if r["f"] is not None]
        d = [r["detail"] for r in y]
        c = {"n": len(x), "triggered": len(y), **{k: sum(bool(r[k]) for r in x) for k in SCORES}, "made_ci": rate_ci([r["made"] for r in x], np.array([r["start"] for r in x])),
             "reported": sum(r["r"] is not None for r in y), "hand_off_r": sum(r["hand_off_r"] is True for r in y), "tags": {}, "made_triggered": sum(r["made"] for r in y)}
        for r in x:
            for tag in [] if r["made"] else r["tags"]:
                c["tags"][tag] = c["tags"].get(tag, 0) + 1
        c["times"] = {k: [v["times"][k] for v in d if v["times"][k] is not None] for k in ("goal1", "goal5", "goal9", "free", "support", "r", "total")}
        c["times"].update(after8=[r["after8"] for r in y], policy=[r["policy_steps"] for r in y])
        c["events"] = {k: [v["events"][k] for v in d if v["events"][k] is not None] for k in EVENTS}
        c["unknown"] = {k: sum(v["unknown"][k] and v["events"][k] is None for v in d) for k in ("drop", "drop_a")}
        c["other_what"] = {}
        for v in d:
            for w in v["other_what"]:
                c["other_what"][w] = c["other_what"].get(w, 0) + 1
        c["plate"] = [v["plate"] for v in d if "plate" in v]
        if b[0] == "H":
            held, small = [r for r in y if r["hold_wait"]], [r for r in y if r["detail"]["slip"] <= SLIP]
            big = [r for r in y if r["detail"]["slip"] > SLIP]
            c.update(held=len(held), made_held=sum(r["made"] for r in held), slip_small=[sum(r["made"] for r in small), len(small)], slip_big=[sum(r["made"] for r in big), len(big)])
        out["cells"][f"{s}_{b}"] = c
    # 分层之后三个去向全做成的：f 和等待末的状态在各支之间相同
    out["triple_strata"] = {}
    for s in SOURCES:
        by = {b: {r["episode"]: r for r in at(s, b)} for b in BRANCHES}
        for w in WAYS:
            all3 = lambda e: all(by[f"{w}{k}"][e]["made"] for k in SOURCES)
            trig = [e for e, r in by[f"{w}1"].items() if r["f"] is not None]
            held = [e for e in trig if by["H1"][e]["hold_wait"]]
            out["triple_strata"][f"{s}_{w}"] = {"triggered": [sum(map(all3, trig)), len(trig)], "held": [sum(map(all3, held)), len(held)] if w == "H" else None}
    out["wait"] = {str(s): [dict(r["detail"]["wait"], slip=r["detail"]["slip"]) for r in at(s, "H1") if r["f"] is not None] for s in SOURCES}
    return out


# ======================================================================
# 出表
# ======================================================================
def lines(rep):
    S, C = rep["summary"], rep["cells"]
    pc = lambda p: f"{100 * p['rate']:.1f}%（{100 * p['ci'][0]:.1f}～{100 * p['ci'][1]:.1f}）"
    pt = lambda p: f"{100 * p['rate']:+.1f}（{100 * p['ci'][0]:+.1f}～{100 * p['ci'][1]:+.1f}）"
    each = lambda p, sign=False: [(("{:+.1f}" if sign else "{:.1f}%") + ("（{:+.1f}～{:+.1f}）" if sign else "（{:.1f}～{:.1f}）")).format(100 * p["by_source"][str(s)], *(100 * q for q in p["ci_by_source"][str(s)])) for s in SOURCES]
    src, names = [f"来源 #{s} {NAMES[s]}" for s in SOURCES], [(cell_name(s, b), C[f"{s}_{b}"]) for s, b in CELLS]
    num = lambda v: "—" if v is None else f"{v:.3g}"
    part = lambda x: "—" if x is None else f"{x[0]}/{x[1]}"
    seen = lambda v, n, fmt="{:.0f}": f"{len(v)}/{n}" + (f"；{spread(v, fmt)}" if v else "")
    out = ["## 主数：同一次提起，三个去向全做成", "", *table(["", "三来源等权平均（95% 区间）", *src], [[f"{WAYS[w]} · {TRIPLES[k]}", pc(rep["triples"][w][k]), *each(rep["triples"][w][k])] for w in WAYS for k in TRIPLES])]
    out += ["同一开头做成几个（0 / 1 / 2 / 3）：", "", *table(["", *src], [[WAYS[w], *(" / ".join(map(str, S["triple"][w]["counts"][str(s)])) for s in SOURCES)] for w in WAYS])]
    out += ["## 四个差值（做成率，百分点）", "", *table(["", "三来源等权平均（95% 区间）", *src], [[k, pt(p), *each(p, True)] for k, p in S["contrasts"].items()])]
    out += ["## 预测", "", *table(["", "内容", "数", "判定"], rep["predictions"])]
    out += ["## 逐格", "", *table(["", "分母", "触发", *SCORES.values(), "做成率（95% 区间）", "报完成", "r 那步手已离开"],
                                  [[n, c["n"], c["triggered"], *(c[k] for k in SCORES), f"{100 * c['made'] / c['n']:.1f}%（{100 * c['made_ci'][0]:.1f}～{100 * c['made_ci'][1]:.1f}）", c["reported"], c["hand_off_r"]] for n, c in names])]
    tags = sorted({t for _, c in names for t in c["tags"]})
    out += ["没做成的打标，可并存：", "", *table(["", "没做成", *tags], [[n, c["n"] - c["made"], *(c["tags"].get(t, 0) for t in tags)] for n, c in names])]
    out += ["O 的原句连续十步报告率：", "", *table(["来源", "报告 / 全部", "其中没触发的"], [[f"#{s}", part([o["reported"], o["n"]]), o["not_forked"]] for s, o in rep["o_report"].items()])]
    out += ["## 单一来源的成对结果（探索，不校正）", "", *table(["前项对后项", "胜 / 负", "McNemar", "按起点翻转"], [[f"{cell_name(p['source'], p['a'])} 对 {cell_name(p['source'], p['b']).split(' · ')[1]}", f"{p['win']} / {p['lose']}", num(p["p_mcnemar"]), num(p["p_flip"])] for p in rep["pairs"]])]
    out += ["## 诊断", "", "分层，做成 / 分母：", "", *table(["", "已触发的", "等待末仍拿着的"], [[n, part([c["made_triggered"], c["triggered"]]), part([c["made_held"], c["held"]]) if "held" in c else "—"] for n, c in names]
                                                          + [[f"#{s} · {WAYS[w]}，三去向全做成", part(rep["triple_strata"][f"{s}_{w}"]["triggered"]), part(rep["triple_strata"][f"{s}_{w}"]["held"])] for s in SOURCES for w in WAYS])]
    out += ["时刻，发生数 / 触发数；中位（最小～最大），从第二句下达起数，O 从 f 起数；实际总步从回合开头数：", "",
            *table(["", "#1 首次成立", "#5 首次成立", "#9 首次成立", "首次离手", "之后首次碰目标支撑", "r"], [[n, *(seen(c["times"][k], c["triggered"]) for k in ("goal1", "goal5", "goal9", "free", "support", "r"))] for n, c in names]),
            *table(["", "头 8 步手的位移（厘米）", "后段策略步", "实际总步"], [[n, spread([100 * v for v in c["times"]["after8"]], "{:.1f}"), spread(c["times"]["policy"]), spread(c["times"]["total"])] for n, c in names])]
    out += ["事件，回合数；首次发生的步，从 f 起数：", "", *table(["", "触发", *EVENTS.values(), "掉落未知（原 / 甲）"], [[n, c["triggered"], *((f"{len(c['events'][k])}；{spread(c['events'][k])}" if c["events"][k] else 0) for k in EVENTS), f"{c['unknown']['drop']} / {c['unknown']['drop_a']}"] for n, c in names])]
    out += ["触及的非目标支撑是什么（回合数，可并存）：", "", *table(["", "类别"], [[n, "、".join(f"{w} {v}" for w, v in sorted(c["other_what"].items(), key=lambda x: -x[1])) or "—"] for n, c in names])]
    plate = [(n, c["plate"]) for (s, b), (n, c) in zip(CELLS, names) if (s if b == "O" else int(b[1:])) == 9]
    rest = [p for (s, b) in CELLS if (s if b == "O" else int(b[1:])) != 9 for p in C[f"{s}_{b}"]["plate"]]
    mm = lambda v, i: spread([1000 * p[i] for p in v], "{:.2f}")
    out += ["盘子在世界里离首帧最远多少（毫米），只算报了完成的：", "", *table(["", "个数", "f 到 r", "r+10 到 r+20"], [[n, len(v), mm(v, 0), mm(v, 1)] for n, v in [*plate, ("去向不是盘子的 14 格合起来", rest)]])]
    W = rep["wait"]
    out += ["等待段（H 三支相同，只算一次）：", "", *table(["来源", "个数", "第 20 步手速（毫米/秒）", "末 5 步手速", "手离记下的位姿（毫米）", "碗在手里的漂移（毫米）", "夹爪累积量"],
                                                [[f"#{s}", len(v), spread([1000 * x["speed"][-1] for x in v], "{:.2f}"), spread([1000 * q for x in v for q in x["speed"]], "{:.2f}"), spread([1000 * x["off"] for x in v], "{:.2f}"), spread([1000 * x["slip"] for x in v], "{:.2f}"), spread([x["grip"] for x in v], "{:.2f}")] for s, v in W.items()])]
    out += ["**事后加的**：下第二句时碗在手里已经滑了多少，做成 / 分母：", "", *table(["", "不超过 1 厘米", "超过 1 厘米"], [[n, part(c["slip_small"]), part(c["slip_big"])] for n, c in names if "slip_small" in c])]
    return out


if __name__ == "__main__":
    from cerebel.evaluation import redirect_synth
    bad = [x for x in redirect_synth.report_items() if not x[1]]
    print("报表的手算例子：" + ("都对" if not bad else f"不对 {bad}"))
    raise SystemExit(bool(bad))
