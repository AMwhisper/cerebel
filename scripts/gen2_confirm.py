"""二代 V2.1"放稳确认"：开发半边复现与演练，以及打开测试半边的唯一入口（判据见 docs/gen2/confirm_freeze.md）。

    python scripts/gen2_confirm.py rehearse [--fake_split] [--out <目录>]     # 只读开发半边（起点 0～24）
    python scripts/gen2_confirm.py open --criteria docs/gen2/confirm_freeze.md  # 打开测试半边，只能跑一次；没有 Jingqi 说"打开"不要跑

rehearse      算出打开时要出的全部表，和冻结稿附录 A、任务里给的 377 回合的数、开发半边报告（runs/gen2_v2_1/report/）逐项比，
              有一个不同就退出码 1。--fake_split 把起点 0～12 当"开发"、13～24 当"测试"，把三列和确认口径的代码走一遍，数字没有意义。
open          先由 evaluation/seal.py 核对：判据文件明确给出、SHA-256 等于冻结值和已提交的版本、已跟踪文件没有改动、输出还不存在。
              输出固定在 runs/gen2_v2_1/confirm/test/，不能换地方。

一次出齐（目录里）：
  report.md            确认口径、只报告的各项、本次登记的预测、误报逐条、旧预测（三列）、全部标签表（三列：开发 / 测试 / 合计）
  labels_<半边>.md     标签表，格式与开发半边的报告相同（由 runs/gen2_v2_1/report/report.py 移来），三个半边各一份
  results.json         上面各表的数；episodes.json 每个回合的标签、首报步和评分
只读逐步记录 npz（evaluation/seal.py 的 load_record）和作业清单 plan.json，不打开 results.json 和日志。
"""
import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from cerebel.config import ROOT
from cerebel.evaluation import confirm_score as cs
from cerebel.evaluation import place_labels as pl
from cerebel.evaluation.seal import STARTS, Sealed, is_dev, load_record, open_test_half

BASE = Path("runs/gen2_v2_1")
OUT = BASE / "confirm"
CRITERIA_SHA256 = "5052b01dd6ec573256c0633113859e30fca27548efb1191a5f8514482eebfc90"     # 提交 9cea31f 里的 docs/gen2/confirm_freeze.md
NAME = {"P1": "P1", "C1_s0": "P2（C1_s0）", "C3_s0": "P3（C3_s0）"}
MAIN = ("C1_s0", "C3_s0")                                           # 确认口径只用 P2、P3
TIPS = ("gripper0_finger_joint1_tip", "gripper0_finger_joint2_tip")
W = 0.010                                                           # 拿起开度报警线（米）
XS = (0, 10, 15, 20, 25, 30, 35, 40, 45, 50)
HALVES = ("开发", "测试", "合计")
# P2、P3 的原成功数：开发半边是补录结果，测试半边由 E1 已公开的成功数算出（冻结稿第 4 节）
N_SUCCESS = {"开发": {("C1_s0", 4): 91, ("C1_s0", 1): 99, ("C3_s0", 4): 88, ("C3_s0", 1): 99},
             "测试": {("C1_s0", 4): 87, ("C1_s0", 1): 100, ("C3_s0", 4): 82, ("C3_s0", 1): 100}}


# ======================================================================
# 读记录
# ======================================================================
def read_one(task, opened):
    """一个回合 → 标签 + 接触史 + 五个办法的首报与评分。"""
    src, model, k, ep, path = task
    rec = load_record(path, opened)
    lab = json.loads(json.dumps(pl.label_episode(rec)))
    for s in lab["segments"]:
        if s["event"] is True or s["event_a"] is True:
            s["touch"] = pl.touch_history(rec, s)
    tau, m, body, mask = lab["tau"], pl.meta_of(rec), np.asarray(rec["contact_bodies"]), np.asarray(rec["contact_mask"])
    last = None if tau is None else (mask[tau - 1] >> np.uint32(24)) & 1                   # τ 步的第 25 个子步
    scores = cs.score(rec)
    fail = {n: cs.report_detail(rec, x["r"]) for n, x in scores.items() if tau is None and x["r"] is not None}
    assert m["instr"] == k
    return {"src": src, "model": model, "k": k, "episode": ep, "start": ep % STARTS, "dev": is_dev(ep), **lab,
            "hand_ever": bool(pl.contact_series(rec, m["site"])["hand"].any()), "closed_ever": bool((np.asarray(rec["action_cmd"])[:, -1] > 0).any()),
            "tips_at_tau": None if tau is None else all(last[body == x].any() for x in TIPS),
            "scores": scores, "false_reports": fail}


def read_all(opened, jobs):
    todo = []
    for src in ("a1", "a2"):
        with open(BASE / src / "plan.json") as f:
            plan = json.load(f)
        todo += [(src, j["model"], j["k"], e, str(Path(j["out"]) / "steps" / f"{j['k']:02d}_ep{e:03d}.npz"))
                 for j in plan["jobs"] for e in j["episodes"] if opened is not None or is_dev(e)]
    with ProcessPoolExecutor(jobs) as ex:
        return list(ex.map(partial(read_one, opened=opened), todo, chunksize=8))


# ======================================================================
# 标签表：由 runs/gen2_v2_1/report/report.py 移来，一个半边一份，格式不变
# ======================================================================
pct = lambda a, b: f"{a}/{b} = {100 * a / b:.1f}%" if b else f"{a}/{b}"
before = lambda r, s: r["tau"] is None or s["t0"] < r["tau"]       # τ 之前开始的持物段（没有 τ 的全算）
joined = lambda x: "、".join(map(str, x)) or "—"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, x)) + " |" for x in rows), ""]


def segs(rs, late=False):
    return [dict(s, model=r["model"], k=r["k"], episode=r["episode"], start=r["start"], src=r["src"], tau=r["tau"])
            for r in rs for s in r["segments"] if before(r, s) != late]


def events(rs):
    q, late = segs(rs), segs(rs, True)
    c = Counter(s["release"] for s in q)
    side = [s for r in rs for s in r["one_sided"]]
    f = lambda key: (sum(s[key] is True for s in q), len({(s["model"], s["episode"]) for s in q if s[key] is True}), len({s["start"] for s in q if s[key] is True}))
    return {"episodes": len(rs), "tau": sum(r["tau"] is not None for r in rs), "no_hold": sum(not r["segments"] for r in rs), "segments": len(q),
            "open": c["open"], "zero": c["zero"], "close": c["close"], "not_released": c[None], "open_and_zero": sum(bool(s["open_and_zero"]) for s in q),
            "event": f("event"), "event_a": f("event_a"), "unknown": sum(s["event"] is None for s in q), "unknown_a": sum(s["event_a"] is None for s in q),
            "drop_seen_early": sum(s["drop_seen_early"] for s in q), "short": sum(s["width"] is None for s in q),
            "side": len(side), "side_event": sum(s["event"] is True for s in side), "late": len(late), "late_event": sum(s["event"] is True for s in late),
            "late_event_a": sum(s["event_a"] is True for s in late)}


def settles(rs):
    q = [r["settle"] for r in rs if r["settle"]]
    return {"n": len(q), "hand_at_tau": sum(r["hand_at_tau"] is True for r in rs), "at_tau": sum(s["at_tau"] is True for s in q), "by_main": sum(s["by_main"] is True for s in q),
            "at_main": sum(s["at_main"] is True for s in q), "resettled": sum(s["resettled"] for s in q), "lost": sum(s["lost"] is True for s in q),
            "seen": sum(s["lost"] in (True, False) for s in q), "unseen": sum(s["lost"] == pl.UNSEEN for s in q), "never": sum(s["first"] is None for s in q),
            "unknown": sum(-1 in s["curve"] or None in (s["at_tau"], s["by_main"], s["at_main"]) for s in q),
            "causes": dict(Counter("+".join(s["lost_why"]) for s in q if s["lost"] is True)),
            "hand_back": sorted(s["lost_step"] - s["tau"] for s in q if s["lost"] is True and "hand" in s["lost_why"]),
            "other_lost": sorted((s["lost_step"] - s["tau"], "+".join(s["lost_why"])) for s in q if s["lost"] is True and "hand" not in s["lost_why"]),
            "curve": [sum(s["curve"][x] == 1 for s in q) for x in range(51)]}


def causes(d):
    text = lambda w: "、".join(pl.CAUSES[x] for x in w.split("+"))
    return "；".join(f"{text(w)} {n}" for w, n in sorted(d["causes"].items(), key=lambda x: -x[1])) or "—"


def label_report(R, half):
    """一个半边的标签报告 → (markdown 行, 各表的数)。half 为"开发"时与 runs/gen2_v2_1/report/report.md 逐字相同。"""
    O, md = {}, []
    title = {"合计": "合计"}.get(half, f"{half}半边")
    note = "（合计，最终数）" if half == "合计" else f"（只是{title}，不作最终核对）"
    sel = lambda **q: [r for r in R if all(r[k] == v for k, v in q.items())]
    G = [(m, k, sel(src="a1", model=m, k=k)) for m in NAME for k in (4, 1)]
    A2 = [("A2 合计", k, sel(src="a2", k=k)) for k in (4, 1)]
    md.append(f"## 1 事件个数（{title}）\n")
    rows = []
    for m, k, rs in G + A2 + [(m, k, sel(src="a2", model=m, k=k)) for m in sorted({r["model"] for r in sel(src="a2")}) for k in (4, 1)]:
        e = events(rs)
        O[f"events/{m}/#{k}"] = e
        if rs:
            rows.append([NAME.get(m, m), f"#{k}", e["episodes"], e["episodes"] - e["tau"], e["segments"], f"{e['open']} / {e['zero']} / {e['close']} / {e['not_released']}",
                         f"{e['event'][0]}（{e['event'][1]} 回合，{e['event'][2]} 起点）" + ("" if e["event"][0] >= 10 else " ⚠<10"),
                         f"{e['event_a'][0]}（{e['event_a'][1]} 回合）", e["side_event"], e["unknown"], e["no_hold"]])
    md += table(["策略", "指令", "回合", "失败", "持物段", "开 / 零 / 全合 / 没脱手", "目标事件（原定义）", "补充甲", "补充乙", "事件未知", "没有持物段的回合"], rows)
    tot = {s: events(sel(src=s)) for s in ("a1", "a2")}
    O["events/total"] = tot
    md.append(f"合计：A1 目标事件 {tot['a1']['event'][0]}、补充甲 {tot['a1']['event_a'][0]}、补充乙 {tot['a1']['side_event']}（单侧夹起 {tot['a1']['side']} 段）；"
              f"A2 {tot['a2']['event'][0]}、{tot['a2']['event_a'][0]}、{tot['a2']['side_event']}（{tot['a2']['side']} 段）。"
              f"开和零都有 {tot['a1']['open_and_zero'] + tot['a2']['open_and_zero']}；掉落未知但已看到掉了 {tot['a1']['drop_seen_early'] + tot['a2']['drop_seen_early']}。")
    md.append(f"延续段里（τ 及之后）新开始的持物段，A1：{tot['a1']['late']} 段，其中目标事件 {tot['a1']['late_event']}、补充甲 {tot['a1']['late_event_a']}。\n")

    md.append("## 2 放稳（A1，有 τ 的回合）\n")
    rows, crow = [], []
    for m, k, rs in G:
        d = O[f"settle/{m}/#{k}"] = settles(rs)
        n = d["n"]
        rows.append([NAME[m], f"#{k}", n, pct(d["hand_at_tau"], n), pct(d["at_tau"], n), f"**{pct(d['by_main'], n)}**", f"{pct(d['at_main'], n)}（中途失稳过 {d['resettled']}）",
                     pct(d["lost"], d["seen"]), d["unseen"], d["never"]])
        crow.append([NAME[m], f"#{k}", *(f"{100 * d['curve'][x] / n:.0f}%" if n else "—" for x in XS)])
    md += table(["策略", "指令", "有 τ", "τ 步手碰碗", "τ 当步已放稳", "主指标：到 τ+40 曾放稳", "τ+40 仍稳", "后续失稳（分母不含看不到）", "看不到", "到 τ+50 没放稳过"], rows)
    md.append("到稳曲线（到 τ+x 为止曾经放稳的比例）\n")
    md += table(["策略", "指令", *(f"τ+{x}" for x in XS)], crow)
    md.append("后续失稳先不满足的是哪一条\n")
    md += table(["策略", "指令", "失稳", "原因（个数）", "手回来碰碗：τ 之后第几步"],
                [[NAME[m], f"#{k}", O[f"settle/{m}/#{k}"]["lost"], causes(O[f"settle/{m}/#{k}"]), joined(O[f"settle/{m}/#{k}"]["hand_back"])] for m, k, _ in G])

    def width_block(key, head):
        md.append(f"### {head}\n")
        rows, groups = [], [(m, k, segs(rs)) for m, k, rs in G]
        groups += [(m, "合", segs(sel(src="a1", model=m))) for m in NAME] + [("三个策略合计", "合", segs(sel(src="a1")))]
        for m, k, q in groups:
            c, a = pl.alarm_counts(q, W, key), pl.auc(q, key)
            n8 = sum(x >= 8 for x in c["leads"])
            O[f"width/{key}/{m}/{k}"] = dict(c, auc=a, lead8=n8)
            rows.append([NAME.get(m, m), f"#{k}" if k != "合" else "#4+#1", len(q), c["events"], "—" if a is None else f"{a:.3f}" + ("" if c["events"] >= 5 else "（不足 5 次）"),
                         f"{c['hit']}（漏 {c['missed']}，其中短段 {c['missed_short']}）", joined(c["leads"]), pct(n8, c["events"]),
                         pct(c["false_alarms"], c["known_not"]), c["known_not_short"], c["unknown"]])
        md.extend(table(["策略", "指令", "持物段", "事件", "开度 AUC", "报到", "报到的提前步数", "提前 ≥ 8 步 / 全部事件", "误报 / 已知不是", "其中打不了分的短段", "未知"], rows))
        c = pl.alarm_counts(segs(sel(src="a2")), W, key)
        n8 = sum(x >= 8 for x in c["leads"])
        O[f"width/{key}/a2"] = {k: v for k, v in c.items() if k not in ("false_alarms", "known_not", "known_not_short")} | {"lead8": n8}
        md.append(f"A2（已知失败，只看事件构成，不算误报与 AUC）：事件 {c['events']}，报到 {c['hit']}，漏 {c['missed']}（短段 {c['missed_short']}）；提前 ≥ 8 步 {pct(n8, c['events'])}。"
                  f"报到的提前步数分布：{'、'.join(f'{a} 步 ×{b}' for a, b in sorted(Counter(c['leads']).items()))}。\n")

    md.append("## 3 拿起开度报警（> 1.0 厘米；只算 τ 之前开始的持物段）\n")
    width_block("event", "原定义（主结果）")
    width_block("event_a", "补充甲（只并排列出）")
    extra = [s for r in (False, True) for s in segs(R, r) if s["event_a"] is True and s["event"] is not True]
    O["extra_a"] = {"n": len(extra), "hand_1cm": sum(s["hand_fell"] >= 0.01 for s in extra)}
    md.append(f"### 补充甲多出来的 {len(extra)} 段（手也降了 1 厘米以上的 {O['extra_a']['hand_1cm']} 段）\n")
    md += table(["来源", "模型", "指令", "回合", "t0–脱手步", "拿起开度（厘米）", "碗降（厘米）", "手降（厘米，负 = 上升）", "手也降 ≥ 1"],
                [[s["src"], s["model"], f"#{s['k']}", s["episode"], f"{s['t0']}–{s['u']}", "—" if s["width"] is None else f"{100 * s['width']:.2f}", f"{100 * s['bowl_fell']:.1f}",
                  f"{100 * s['hand_fell']:.1f}", "是" if s["hand_fell"] >= 0.01 else ""] for s in extra])

    md.append(f"## 4 双方预测的{title}数值{note}\n")
    h = {m: O[f"settle/{m}/#4"] for m in NAME}
    fail = [r for r in R if r["tau"] is None and r["model"] != "P1"]
    ev = lambda key: sum(any(s[key] is True for s in r["segments"]) for r in fail)
    w, au = O["width/event/三个策略合计/合"], {m: O[f"width/event/{m}/合"] for m in NAME}
    rows = [["Claude 1", "P1 #4 τ 步手碰碗在 25%～55%", pct(h["P1"]["hand_at_tau"], h["P1"]["n"])],
            ["Claude 2", "E1 失败里有目标事件的 ≥ 20%", f"{pct(ev('event'), len(fail))}（补充甲：{pct(ev('event_a'), len(fail))}）"],
            ["Claude 3a", "满 5 次的策略，AUC ≥ 0.75", "；".join(f"{NAME[m]} {d['auc'] if d['auc'] is None else round(d['auc'], 3)}（{d['events']} 次）" for m, d in au.items())],
            ["Claude 3b", "开度 > 1.0 厘米，三个策略合计误报 ≥ 15%", pct(w["false_alarms"], w["known_not"])],
            *[[f"Astra 1 {NAME[m]}", "#4 τ 步手碰碗 > 30%", pct(h[m]["hand_at_tau"], h[m]["n"])] for m in MAIN],
            *[[f"Astra 2 {NAME[m]}", "#4 到 τ+40 曾放稳比 τ 当步至少高 30 个百分点", f"{pct(h[m]['by_main'], h[m]['n'])} 减 {pct(h[m]['at_tau'], h[m]['n'])}，差 {100 * (h[m]['by_main'] - h[m]['at_tau']) / max(h[m]['n'], 1):.1f} 点"] for m in MAIN]]
    O["predictions"] = rows
    enough = [d["auc"] for d in au.values() if d["events"] >= 5]
    share = lambda d, x: d[x] / max(d["n"], 1)
    O["predictions_hold"] = [0.25 <= share(h["P1"], "hand_at_tau") <= 0.55, ev("event") >= 0.20 * len(fail), min(enough) >= 0.75 if enough else None,
                             w["false_alarms"] >= 0.15 * w["known_not"], *(share(h[m], "hand_at_tau") > 0.30 for m in MAIN),
                             *(share(h[m], "by_main") - share(h[m], "at_tau") >= 0.30 for m in MAIN)]
    md += table(["预测", "内容", title], rows)

    md.append("## 5 标签核对\n")
    ok = [r for r in sel(src="a1") if r["tau"] is not None]
    had = lambda rs: sum(any(before(r, s) for s in r["segments"]) for r in rs)
    O["held"] = {"all": [had(ok), len(ok)], **{f"{m}/#{k}": [had([r for r in rs if r["tau"]]), sum(r["tau"] is not None for r in rs)] for m, k, rs in G}}
    md.append(f"A1 成功回合里 τ 之前曾经“拿着”的：{pct(*O['held']['all'])}（要求 ≥ 95%）。分开：" + "；".join(f"{a} {pct(*b)}" for a, b in O["held"].items() if a != "all"))
    O["not_held"] = [[r["model"], r["k"], r["episode"]] for r in ok if not any(before(r, s) for s in r["segments"])]
    md.append(f"没有的：{O['not_held']}")
    return md, O


# ======================================================================
# 审阅后加的标签表：误报的第三类、接触史两种口径、失败构成、τ 步两侧指尖
# ======================================================================
KINDS = ("有目标事件（原定义）", "只有补充甲的事件", "只有补充乙的事件", "最后一段到记录结束还拿着", "掉落未知", "拿起过，都是开命令伴随脱手或没掉落",
         "碰到过碗，没有拿起", "从没碰到碗，合过爪", "从没碰到碗，也没合爪")


def failure_kind(r):
    """失败回合只归一类，按 KINDS 里能归的先后；判断次序与开发半边报告的 crosscheck.py 相同。"""
    s = r["segments"]
    if any(x["event"] is True for x in s):
        return KINDS[0]
    if any(x["event_a"] is True for x in s):
        return KINDS[1]
    if s:
        return KINDS[3] if s[-1]["u"] is None else KINDS[4] if s[-1]["event"] is None else KINDS[5]
    if any(x["event"] is True for x in r["one_sided"]):
        return KINDS[2]
    return KINDS[6] if r["hand_ever"] else KINDS[7] if r["closed_ever"] else KINDS[8]


def extra_report(R):
    O = {}
    for who, rs in (*((m, [r for r in R if r["src"] == "a1" and r["model"] == m]) for m in NAME), ("三个策略合计", [r for r in R if r["src"] == "a1"])):
        q = [s for s in segs(rs) if s["event"] is False]
        only = [s for s in q if s["event_a"] is True]
        fire = lambda x: sum(s["width"] is not None and s["width"] > W for s in x)
        O[f"third/{who}"] = {"known_not": len(q), "false_alarms": fire(q), "only_a": len(only), "only_a_fired": fire(only)}
    for src in ("a1", "a2"):
        for k in (4, 1):
            q = [s for r in R if r["src"] == src and r["k"] == k for s in r["segments"] if "touch" in s]
            for key, x in (("event", [s for s in q if s["event"] is True]), ("only_a", [s for s in q if s["event"] is not True])):
                t = [s["touch"] for s in x]
                O[f"touch/{src}/#{k}/{key}"] = {"n": len(t), "before4": sum(bool(y["before4"]) for y in t), "before4_bodies": dict(Counter("+".join(y["before4"]) for y in t if y["before4"])),
                                                "whole": {w: sum(y["whole"] == w for y in t) for w in pl.TOUCH}, "new_at_u": sum(y["new_at_u"] for y in t),
                                                "first": sorted(y["first"] for y in t if y["first"] is not None)}
    for who, f in (("E1", lambda r: r["model"] != "P1"), ("P1", lambda r: r["model"] == "P1")):
        for k in (4, 1):
            c = Counter(failure_kind(r) for r in R if r["tau"] is None and r["k"] == k and f(r))
            O[f"failures/{who}/#{k}"] = {x: c[x] for x in KINDS}
    for m in NAME:
        for k in (4, 1):
            q = [r["tips_at_tau"] for r in R if r["src"] == "a1" and r["model"] == m and r["k"] == k and r["tau"] is not None]
            O[f"tips/{m}/#{k}"] = [sum(q), len(q)]
    return O


def three_columns(outs):
    """全部标签表，三列：开发 / 测试 / 合计。outs = {半边: 各表的数，没打开的为 None}。"""
    md = []

    def block(title, head, rows):
        md.append(f"### {title}\n")
        md.extend(table([*head, *HALVES], [[*key, *("封存" if outs[h] is None else fn(outs[h]) for h in HALVES)] for key, fn in rows]))
    groups = [(NAME.get(m, m), m, k) for m in (*NAME, "A2 合计") for k in (4, 1)]
    E = [("回合 / 失败", lambda e: f"{e['episodes']} / {e['episodes'] - e['tau']}"),
         ("持物段：开 / 零 / 全合 / 没脱手", lambda e: f"{e['segments']}：{e['open']} / {e['zero']} / {e['close']} / {e['not_released']}"),
         ("目标事件（原定义）", lambda e: f"{e['event'][0]}（{e['event'][1]} 回合，{e['event'][2]} 起点）"), ("补充甲", lambda e: f"{e['event_a'][0]}（{e['event_a'][1]} 回合）"),
         ("补充乙", lambda e: e["side_event"]), ("事件未知", lambda e: e["unknown"]), ("没有持物段的回合", lambda e: e["no_hold"])]
    block("事件个数", ["策略", "指令", "项"], [((n, f"#{k}", x), lambda o, m=m, k=k, f=f: f(o[f"events/{m}/#{k}"])) for n, m, k in groups for x, f in E])
    models = sorted({x.split("/")[1] for o in outs.values() if o for x in o if x.startswith("events/C")} - set(NAME))
    empty = events([])
    block("A2 按模型：原定义 / 补充甲 / 补充乙（回合数）", ["模型", "指令"],
          [((m, f"#{k}"), lambda o, m=m, k=k: (lambda e: f"{e['event'][0]} / {e['event_a'][0]} / {e['side_event']}（{e['episodes']}）")(o.get(f"events/{m}/#{k}", empty))) for m in models for k in (4, 1)])
    T = lambda s, f: (lambda o: f(o["events/total"][s]))
    block("事件合计与延续段", ["项"], [((f"{s.upper()} 原定义 / 补充甲 / 补充乙（单侧夹起的段）",), T(s, lambda e: f"{e['event'][0]} / {e['event_a'][0]} / {e['side_event']}（{e['side']}）")) for s in ("a1", "a2")]
          + [((f"{s.upper()} 开和零都有；掉落未知但已看到掉了",), T(s, lambda e: f"{e['open_and_zero']}；{e['drop_seen_early']}")) for s in ("a1", "a2")]
          + [(("A1 延续段里新开始的持物段（目标事件 / 补充甲）",), T("a1", lambda e: f"{e['late']}（{e['late_event']} / {e['late_event_a']}）"))])
    block("失败回合的构成（每个回合只归一类；E1 = P2、P3 和 A2）", ["范围", "指令", "归类"],
          [((w, f"#{k}", x), lambda o, w=w, k=k, x=x: o[f"failures/{w}/#{k}"][x]) for w in ("E1", "P1") for k in (4, 1) for x in KINDS])
    S = [("有 τ", lambda d: d["n"]), ("τ 步手碰碗", lambda d: pct(d["hand_at_tau"], d["n"])), ("τ 当步已放稳", lambda d: pct(d["at_tau"], d["n"])),
         ("**主指标：到 τ+40 曾放稳**", lambda d: pct(d["by_main"], d["n"])), ("τ+40 仍稳（中途失稳过）", lambda d: f"{pct(d['at_main'], d['n'])}（{d['resettled']}）"),
         ("后续失稳（分母不含看不到）", lambda d: pct(d["lost"], d["seen"])), ("看不到 / 到 τ+50 没放稳过", lambda d: f"{d['unseen']} / {d['never']}"), ("后续失稳先不满足的", causes),
         ("手回来碰碗：次数，最早 / 中位 / 最晚", lambda d: f"{len(d['hand_back'])}，τ+{d['hand_back'][0]} / {np.median(d['hand_back']):g} / {d['hand_back'][-1]}" if d["hand_back"] else "0"),
         (f"到稳曲线 τ+{'、'.join(map(str, XS))}（%）", lambda d: " ".join(f"{100 * d['curve'][x] / d['n']:.0f}" for x in XS) if d["n"] else "—")]
    block("放稳与后续失稳（A1）。放稳之后策略还在继续执行，手会回来碰碗，所以\"τ+40 仍稳\"会偏低", ["策略", "指令", "项"],
          [((NAME[m], f"#{k}", x), lambda o, m=m, k=k, f=f: f(o[f"settle/{m}/#{k}"])) for m in NAME for k in (4, 1) for x, f in S])
    block("事后：τ 步第 25 个子步两侧指尖都碰着碗", ["策略", "指令"], [((NAME[m], f"#{k}"), lambda o, m=m, k=k: pct(*o[f"tips/{m}/#{k}"])) for m in NAME for k in (4, 1)])
    A = [("持物段里的事件 / 未知", lambda c: f"{c['events']} / {c['unknown']}"), ("AUC", lambda c: "—" if c["auc"] is None else f"{c['auc']:.3f}" + ("" if c["events"] >= 5 else "（不足 5 次）")),
         ("报到 / 漏（其中短段）", lambda c: f"{c['hit']} / {c['missed']}（{c['missed_short']}）"), ("提前 ≥ 8 步 / 全部事件", lambda c: pct(c["lead8"], c["events"])),
         ("误报 / 已知不是", lambda c: pct(c["false_alarms"], c["known_not"]))]
    wg = [(NAME[m], f"#{k}", f"{m}/{k}") for m in NAME for k in (4, 1)] + [(NAME[m], "#4+#1", f"{m}/合") for m in NAME] + [("三个策略合计", "#4+#1", "三个策略合计/合")]
    for key, n in (("event", "原定义（主结果）"), ("event_a", "补充甲（只并排列出）")):
        block(f"拿起开度 > 1.0 厘米报警，{n}", ["策略", "指令", "项"],
              [((a, b, x), lambda o, g=g, f=f, key=key: f(o[f"width/{key}/{g}"])) for a, b, g in wg for x, f in A]
              + [(("A2", "#4+#1", x), lambda o, f=f, key=key: f(o[f"width/{key}/a2"])) for x, f in (A[0], A[2], A[3])])
    block("误报的补充数：\"仅补充甲\"单列成第三类，移出分母（主结果的分母不变）", ["策略", "项"],
          [((NAME.get(m, m), x), lambda o, m=m, f=f: f(o[f"third/{m}"])) for m in (*NAME, "三个策略合计") for x, f in (
              ("原分母：误报 / 已知不是", lambda c: pct(c["false_alarms"], c["known_not"])), ("第三类：仅补充甲的段（其中报警）", lambda c: f"{c['only_a']}（{c['only_a_fired']}）"),
              ("补充：移出第三类之后", lambda c: pct(c["false_alarms"] - c["only_a_fired"], c["known_not"] - c["only_a"])))])
    tg = [(s, k, key, n) for s in ("a1", "a2") for k in (4, 1) for key, n in (("event", "原定义"), ("only_a", "仅补充甲"))]
    bodies = lambda d: "；".join(f"{a} {b}" for a, b in sorted(d.items(), key=lambda x: -x[1]))
    block("接触史，口径一：脱手前 4 步（u−4 … u−1）碗碰过手以外的刚体", ["来源", "指令", "事件"],
          [((s.upper(), f"#{k}", n), lambda o, g=f"touch/{s}/#{k}/{key}": (lambda d: f"{d['before4']}/{d['n']}" + (f"（{bodies(d['before4_bodies'])}）" if d["before4"] else ""))(o[g])) for s, k, key, n in tg])
    block("接触史，口径二：整段（拿起到脱手前一步；段内没碰、脱手步才碰到的单列）。只写先后，不判断是不是碰落", ["来源", "指令", "事件", "归类"],
          [((s.upper(), f"#{k}", n, w), lambda o, g=f"touch/{s}/#{k}/{key}", w=w: o[g]["whole"][w]) for s, k, key, n in tg for w in pl.TOUCH]
          + [((s.upper(), f"#{k}", n, "段内碰过、脱手步又碰到新的一类；第一次碰到外物在脱手前几步"), lambda o, g=f"touch/{s}/#{k}/{key}": f"{o[g]['new_at_u']}；{joined(o[g]['first'])}") for s, k, key, n in tg])
    block("标签核对：成功回合在 τ 之前曾经拿着", ["范围"], [((x,), lambda o, x=x: pct(*o["held"][x])) for x in ("all", *(f"{m}/#{k}" for m in NAME for k in (4, 1)))])
    return md


def old_predictions(outs):
    """旧的双方预测（补录设计第 7 节），原定义，三列，合计为最终数。"""
    base = next(o for o in outs.values() if o)["predictions"]
    last = outs["合计"]
    word = {True: "成立", False: "不成立", None: "没有满 5 次的策略"}
    rows = [[*base[i][:2], *("封存" if outs[h] is None else outs[h]["predictions"][i][2] for h in HALVES), "—" if last is None else word[last["predictions_hold"][i]]] for i in range(len(base))]
    return ["## 旧预测（补录设计第 7 节，原定义；合计为最终数）\n", *table(["预测", "内容", *HALVES, "按合计"], rows)]


# ======================================================================
# 确认口径（只在一个半边之内算，不合并）
# ======================================================================
P = lambda x: f"{100 * x:+.1f}"


def confirm(R, half):
    """→ (markdown 行, 数)。half = "测试"时就是冻结稿第 4 节的确认；"开发"是复现。"""
    ok = [r for r in R if r["src"] == "a1" and r["tau"] is not None]
    fails = [r for r in R if r["tau"] is None]
    only = lambda ms, ks=(4, 1): [r for r in ok if r["model"] in ms and r["k"] in ks]
    main, all3 = only(MAIN), only(tuple(NAME))
    others = cs.METHODS[1:4]
    pops = [("**P2 + P3，#4 + #1（确认口径）**", main), *((f"{NAME[m]}，#4 + #1", only((m,))) for m in MAIN), *((f"P2 + P3，#{k}", only(MAIN, (k,))) for k in (4, 1)),
            *((f"{NAME[m]}，#{k}", only((m,), (k,))) for m in MAIN for k in (4, 1)), ("P1，#4 + #1（探索性）", only(("P1",))), *((f"P1，#{k}（探索性）", only(("P1",), (k,))) for k in (4, 1)),
            ("三个策略合计", all3)]
    O = {"n": {n: len(rs) for n, rs in pops}, "summary": {n: {m: cs.summary(rs, m) for m in cs.METHODS} for n, rs in pops if rs},
         "paired": {n: {b: cs.paired(rs, cs.B, b) for b in cs.METHODS[1:]} for n, rs in pops if rs}}
    S, D = O["summary"][pops[0][0]], O["paired"][pops[0][0]]
    O["verdict"] = v = cs.verdict(D[cs.P10], S[cs.B])
    ci = lambda x: f"{P(x['ci'][0])}～{P(x['ci'][1])}"
    d = D[cs.P10]
    md = [f"## {half}半边：确认口径\n",
          f"- 回合：P2、P3 的原成功回合 {len(main)} 个。主差（规则乙 − 谓词连续 10 步，首报落在稳定区间）**{P(d['diff'])} 个百分点，95% 区间 {ci(d)}**，"
          f"胜 {d['win']} / 负 {d['lose']}，McNemar 精确检验 p = {d['p']:.2g}。",
          f"- 规则乙的报出率（r ≤ τ+50）{pct(S[cs.B]['on_time'], len(main))}。",
          f"- 95% 下界 > 10 个百分点：{'满足' if v['lower_bound_ok'] else '不满足'}；报出率 ≥ 95%：{'满足' if v['report_rate_ok'] else '不满足'} → "
          + (f"**{'通过' if v['passed'] else '没通过'}**\n" if half == "测试" else f"按同一口径{'会通过' if v['passed'] else '不会通过'}（开发半边不作确认）\n")]
    counts = {}
    for n, f in (("P2、P3 的 A1 失败", lambda r: r["src"] == "a1" and r["model"] in MAIN), ("P1 的 A1 失败", lambda r: r["src"] == "a1" and r["model"] == "P1"),
                 ("A2 失败（只作压力检查）", lambda r: r["src"] == "a2")):
        q = [r for r in fails if f(r)]
        counts[n] = {"n": len(q), **{m: sum(r["scores"][m]["r"] is not None for r in q) for m in cs.METHODS}}
    O["false_reports"] = counts

    def methods_table(title, rs):
        rows = []
        for m in cs.METHODS:
            s = cs.summary(rs, m)
            q = s["quantiles"]
            rows.append([f"**{m}**" if m == cs.B else m, s["on_time"], s["missed"], s["late"], pct(s["stable"], s["n"]), pct(s["settled"], s["n"]), s["hand"],
                         "—" if q[50] is None else " / ".join(f"{q[p]:g}" for p in q), s["before_tau"]])
        return [f"### 五个办法，{title}（{len(rs)} 回合）\n", *table(["办法", "报出（按时）", "漏报", "晚报", "稳定区间", "放稳(r)", "报时手碰着", "首报 − τ：最早 / 10% / 25% / 中位 / 75% / 90% / 最晚", "早于 τ 报"], rows)]
    md += methods_table("P2 + P3", main) + methods_table("P1（探索性：同一模型、同一批起点在旧任务链里看过）", only(("P1",))) + methods_table("三个策略合计", all3)
    md += ["### 稳定区间，按策略 × 指令\n", *table(["策略", "指令", "原成功", *cs.METHODS], [[NAME[m], f"#{k}", len(rs), *(sum(r["scores"][n]["stable"] for r in rs) for n in cs.METHODS)]
                                                                             for m in NAME for k in (4, 1) for rs in [only((m,), (k,))]])]
    md += ["### 配对差：规则乙减去各对照（稳定区间；只有第一行第一个对照是确认，其余只报告）\n",
           *table(["范围", "回合", "对照", "差（百分点）", "95% 区间", "胜 / 负", "p", "都按时报的回合", "规则乙早几步（中位，负 = 晚）"],
                  [[n, x["n"], b, P(x["diff"]), ci(x), f"{x['win']} / {x['lose']}", f"{x['p']:.2g}", x["joint"], "—" if x["lag_median"] is None else f"{x['lag_median']:g}"]
                   for n, y in O["paired"].items() for b in others for x in [y[b]]])]
    md += ["### 失败回合的误报（查到超时）\n", *table(["范围", "失败回合", *cs.METHODS], [[n, *c.values()] for n, c in counts.items()])]
    lst = [[r["src"], r["model"], f"#{r['k']}", r["episode"], m, *(x[q] for q in ("r", "d", "inside_last5", "inside_steps", "width", "grip_open", "hand", "support", "moved_10", "pred"))]
           for r in fails for m, x in r["false_reports"].items()]
    O["false_report_list"] = lst
    md += ["误报逐条：\n", *table(["来源", "模型", "指令", "回合", "办法", "首报步", "d（米）", "最近 5 帧在区域内", "全程在区域内几步", "开度", "命令开", "手碰着", "有支撑", "最近 10 步最大位移", "谓词"], lst)] if lst else [
        "没有误报。零误报也不等于没有：上界未证实。\n"]
    O["not_on_time"] = [[r["model"], f"#{r['k']}", r["episode"], m, "漏报" if x["r"] is None else f"晚报 τ+{x['rel']}"] for r in ok for m, x in r["scores"].items() if not x["on_time"]]
    md += ["### 漏报与晚报的回合\n", *table(["模型", "指令", "回合", "办法", ""], O["not_on_time"])]

    one, k1 = D[cs.P20], O["summary"].get("P2 + P3，#1")
    n1, gap = k1[cs.B]["n"], (k1[cs.B]["stable"] - k1[cs.B]["settled"]) / k1[cs.B]["n"]
    f0, hb, h10 = counts["P2、P3 的 A1 失败"], S[cs.B]["hand"], S[cs.P10]["hand"]
    out = lambda m: f"漏 {S[m]['missed']}、晚 {S[m]['late']}"
    pred = [["Claude ①", "主差在 +20～+34 个百分点之间", P(d["diff"]), 0.20 <= d["diff"] <= 0.34],
            ["Claude ②", "规则乙 − 谓词连续 20 步，绝对值 ≤ 4 个百分点", P(one["diff"]), abs(one["diff"]) <= 0.04],
            ["Claude ③", "规则乙报出率 ≥ 98%", pct(S[cs.B]["on_time"], len(main)), S[cs.B]["on_time"] >= 0.98 * len(main)],
            ["Claude ④", "P2、P3 的失败回合里零误报（规则乙）", f"{f0[cs.B]}/{f0['n']}", f0[cs.B] == 0],
            ["Astra 1", "都按时报的回合，连续 20 步的首报步 − 乙的首报步，中位数 ≥ 3 步", f"{one['lag_median']:g} 步（{one['joint']} 回合）", one["lag_median"] >= 3],
            ["Astra 2", "乙首报时手还碰碗的回合，至多为连续 10 步的四分之一（只计按时首报）", f"{hb} 对 {h10}（乙{out(cs.B)}；连续 10 步{out(cs.P10)}）", 4 * hb <= h10],
            ["Astra 3", "#1 里乙的稳定区间比例比放稳(r) 至少高 8 个百分点", f"{k1[cs.B]['stable']} − {k1[cs.B]['settled']}，共 {n1} 回合，{P(gap)}", gap >= 0.08]]
    O["new_predictions"] = pred
    md += [f"### 本次登记的预测，{half}半边" + ("" if half == "测试" else "（只是开发半边的数，预测说的是测试半边）") + "\n",
           *table(["预测", "内容", "数值", "成立" if half == "测试" else "若按这些数"], [[*x[:3], "是" if x[3] else "否"] for x in pred])]
    return md, O


# ======================================================================
# 复现核对：冻结稿附录 A、任务里给的数、开发半边报告
# ======================================================================
APPENDIX = {cs.B: (554, 0, 521, 488, 14, 15, 0, 0), cs.P10: (557, 0, 377, 370, 136, 9, 0, 0), cs.P20: (556, 0, 519, 468, 26, 19, 0, 0),
            cs.GEOM: (557, 0, 501, 493, 36, 14, 0, 0), cs.A: (554, 1, 527, 520, 20, 13, 0, 0)}                 # 报出、晚报、稳定区间、放稳(r)、手碰着、首报中位、误报 A1、A2
BY_CELL = {("P1", 4): (86, 79, 64, 78, 78, 80), ("P1", 1): (94, 94, 67, 94, 82, 93), ("C1_s0", 4): (91, 81, 58, 83, 83, 84), ("C1_s0", 1): (99, 98, 73, 92, 90, 95),
           ("C3_s0", 4): (88, 70, 30, 73, 73, 78), ("C3_s0", 1): (99, 99, 85, 99, 95, 97)}                     # 原成功、五个办法的稳定区间
PAIRED = {cs.P10: (27.1, 22.3, 32.0, 102, 0, 375, -5), cs.P20: (0.3, -2.1, 2.6, 10, 9, 374, 5), cs.GEOM: (1.9, -1.1, 4.9, 17, 10, 375, -1)}
M377 = {cs.B: (375, 348, 316, 13, 0), cs.P10: (377, 246, 240, 100, 0), cs.P20: (376, 347, 297, 20, 0), cs.GEOM: (377, 341, 334, 23, 0), cs.A: (375, 354, 347, 17, 1)}   # 报出、稳定区间、放稳(r)、手碰着、晚报


def reproduce(R, C, label_md, O, E):
    """→ [[项, 应为, 实际, 相同]]。区间允许差 0.5 个百分点，其余必须完全相同。"""
    rows = []
    add = lambda what, want, got, ok=None: rows.append([what, want, got, want == got if ok is None else ok])
    S3, S2 = C["summary"]["三个策略合计"], C["summary"]["**P2 + P3，#4 + #1（确认口径）**"]
    n_a1 = lambda m: sum(C["false_reports"][x][m] for x in ("P2、P3 的 A1 失败", "P1 的 A1 失败"))
    add("A1 原成功；失败 A1、A2", [557, 43, 264], [C["n"]["三个策略合计"], *(sum(r["tau"] is None and r["src"] == s for r in R) for s in ("a1", "a2"))])
    for m, w in APPENDIX.items():
        s = S3[m]
        add(f"附录 A {m}", list(w), [*(s[x] for x in ("on_time", "late", "stable", "settled", "hand", "median")), n_a1(m), C["false_reports"]["A2 失败（只作压力检查）"][m]])
    for (p, k), w in BY_CELL.items():
        q = [r for r in R if r["src"] == "a1" and r["tau"] is not None and (r["model"], r["k"]) == (p, k)]
        add(f"附录 A 稳定区间 {p} #{k}", list(w), [len(q), *(sum(r["scores"][m]["stable"] for r in q) for m in cs.METHODS)])
    for b, (diff, lo, hi, *rest) in PAIRED.items():
        x = C["paired"]["**P2 + P3，#4 + #1（确认口径）**"][b]
        add(f"附录 A 配对差 规则乙 − {b}：差、胜、负、都报、早几步", [diff, *rest], [round(100 * x["diff"], 1), x["win"], x["lose"], x["joint"], x["lag_median"]])
        got = [100 * v for v in x["ci"]]
        add(f"附录 A 配对差 规则乙 − {b}：95% 区间（允许差 0.5）", [lo, hi], [round(v, 2) for v in got], all(abs(a - g) <= 0.5 for a, g in zip((lo, hi), got)))
    for m, w in M377.items():
        add(f"377 回合 {m}", list(w), [S2[m][x] for x in ("on_time", "stable", "settled", "hand", "late")])
    add("乙与连续 20 步共同报出、首报差中位", [374, 5], [C["paired"]["**P2 + P3，#4 + #1（确认口径）**"][cs.P20][x] for x in ("joint", "lag_median")])
    k1 = C["summary"]["P2 + P3，#1"][cs.B]
    add("#1 的 198 回合：乙稳定区间、放稳(r)", [198, 197, 165], [k1["n"], k1["stable"], k1["settled"]])
    for s in ("a1", "a2"):                                          # 与第 5 步时存下的标签逐回合比
        with open(BASE / s / "labels_dev.json") as f:
            want = {(r["model"], r["k"], r["episode"]): r for r in json.load(f)["episodes"]}
        got = {(r["model"], r["k"], r["episode"]): r for r in R if r["src"] == s}
        strip = lambda r: {x: ([{a: b for a, b in g.items() if a != "touch"} for g in r[x]] if x == "segments" else r[x]) for x in next(iter(want.values()))}
        add(f"{s} 标签与 labels_dev.json 逐回合相同", len(want), sum(strip(got[x]) == want[x] for x in want) if got.keys() == want.keys() else -1)
    add("标签报告与 report.md 逐字相同", True, "\n".join(label_md) + "\n" == (BASE / "report" / "report.md").read_text())
    with open(BASE / "report" / "report.json") as f:
        old = json.load(f)
    add("标签报告与 report.json 逐项相同", len(old), sum(json.loads(json.dumps(O[x])) == old[x] for x in old))
    add("误报 / 已知不是（原分母），第三类及其中报警", [177, 585, 3, 2], [E["third/三个策略合计"][x] for x in ("false_alarms", "known_not", "only_a", "only_a_fired")])
    add("脱手前 4 步碰过外物：A1 #4、A2 #4、A1 #1、A2 #1", [[4, 10], [22, 42], [0, 5], [0, 21]], [[E[f"touch/{g}/event"][x] for x in ("before4", "n")] for g in ("a1/#4", "a2/#4", "a1/#1", "a2/#1")])
    add("E1 失败构成 #4", [46, 6, 3, 15, 0, 70, 17, 57, 19], list(E["failures/E1/#4"].values()))
    add("E1 失败构成 #1", [23, 12, 0, 0, 0, 3, 16, 0, 0], list(E["failures/E1/#1"].values()))
    add("τ 步两侧指尖（事后）", [[41, 86], [81, 94], [47, 91], [91, 99], [58, 88], [79, 99]], [E[f"tips/{m}/#{k}"] for m in NAME for k in (4, 1)])
    return rows


# ======================================================================
def build(R, half_of, out, header, expect_n):
    """全部表 → out 目录。half_of(行) → "开发" / "测试"。"""
    parts = {h: [r for r in R if h == "合计" or half_of(r) == h] for h in HALVES}
    if not parts["测试"]:
        parts["测试"] = parts["合计"] = None
    if expect_n:
        for h in HALVES[:2]:
            got = parts[h] and {(m, k): sum(r["tau"] is not None for r in parts[h] if r["src"] == "a1" and (r["model"], r["k"]) == (m, k)) for m, k in N_SUCCESS[h]}
            if got and got != N_SUCCESS[h]:
                raise SystemExit(f"{h}半边 P2、P3 的原成功数 {got} 与应有的 {N_SUCCESS[h]} 不同，停下查原因")
    if any(r["tau"] is not None for r in R if r["src"] == "a2"):
        raise SystemExit("A2 里有成功回合，停下查原因")
    label = {h: rs and label_report(rs, h) for h, rs in parts.items()}
    extra = {h: rs and extra_report(rs) for h, rs in parts.items()}
    outs = {h: label[h] and {**label[h][1], **extra[h]} for h in HALVES}
    conf = {h: confirm(parts[h], h) for h in ("测试", "开发") if parts[h]}
    md = [*header, *(x for h in conf for x in conf[h][0]), *old_predictions(outs), "## 标签表（三列）\n", *three_columns(outs)]
    if "测试" not in conf:
        md.insert(len(header), "测试半边封存，没有打开；下面只有开发半边的数，三列里的\"测试\"和\"合计\"写\"封存\"。\n")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(md) + "\n")
    for h in HALVES:
        if label[h]:
            (out / f"labels_{h}.md").write_text("\n".join(label[h][0]) + "\n")
    (out / "results.json").write_text(json.dumps({"confirm": {h: c[1] for h, c in conf.items()}, "labels": outs}, ensure_ascii=False, indent=1))
    (out / "episodes.json").write_text(json.dumps(R, ensure_ascii=False))
    return conf, label, extra


def rehearse(a):
    out = Path(a.out) if a.out else OUT / ("fake_split" if a.fake_split else "dev")
    if out.exists():
        raise SystemExit(f"{out} 已存在，不覆盖；换一个 --out")
    R = read_all(None, a.jobs)
    assert all(r["dev"] and r["start"] < 25 for r in R)
    if a.fake_split:
        build(R, lambda r: "开发" if r["start"] < 13 else "测试", out, ["# 假切分演练：起点 0～12 当\"开发\"，13～24 当\"测试\"。全部来自开发半边，数字没有意义，只为走一遍代码\n"], False)
        return print(f"{out}：假切分演练，{len(R)} 回合，全部起点 < 25")
    conf, label, extra = build(R, lambda r: "开发", out, ["# 放稳确认：开发半边的复现与演练\n"], True)
    rows = reproduce(R, conf["开发"][1], label["开发"][0], label["开发"][1], extra["开发"])
    bad = [x for x in rows if not x[3]]
    text = ["# 复现核对（区间允许差 0.5 个百分点，其余必须完全相同）\n", *table(["项", "应为", "实际", "相同"], [[*x[:3], "是" if x[3] else "**否**"] for x in rows])]
    text.append(f"{len(rows) - len(bad)}/{len(rows)} 项相同。读了 {len(R)} 个逐步记录，回合编号 % 50 全部 < 25。")
    (out / "check.md").write_text("\n".join(text) + "\n")
    print("\n".join(text), f"\n输出：{sorted(x.name for x in out.iterdir())}")
    sys.exit(1 if bad else 0)


def open_test(a):
    out = OUT / "test"
    opened = open_test_half(a.criteria, CRITERIA_SHA256, out, ROOT)
    R = read_all(opened, a.jobs)
    i = opened.info
    header = [f"# 放稳确认：测试半边（{i['time']} 打开）\n", f"判据文件 {i['criteria']}，SHA-256 {i['sha256']}；代码提交 {i['commit']}。\n"]
    conf, *_ = build(R, lambda r: "开发" if r["dev"] else "测试", out, header, True)
    print("\n".join(conf["测试"][0][:5]), f"\n完整报告：{out}/report.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rehearse")
    p.add_argument("--fake_split", action="store_true")
    p.add_argument("--out", default=None)
    q = sub.add_parser("open")
    q.add_argument("--criteria", required=True)
    for x in (p, q):
        x.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    os.chdir(ROOT)
    try:
        rehearse(a) if a.cmd == "rehearse" else open_test(a)
    except Sealed as e:
        raise SystemExit(f"拒绝：{e}")


if __name__ == "__main__":
    main()
