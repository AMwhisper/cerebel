"""继续时把手感还回去（I）的核对、数法、判据、预测、报表（设计见 docs/gen2/resume_feel.md 第 5～8 节和登记）。只用 numpy，离线读逐步记录，不载入中间层。喂给模型的五样要用 torch 拼，在 feel_replay.py。

时间：第 s 步从 1 数，按步的数组第 s 步在第 s−1 行，State 的第 s 行是第 s 步执行之后。第 t 步 = 喊停以前的最后一步；C、E 停的是第 t+1～t+80 步，重算的那一口从第 t+81 步起，D 从第 t+1 步起。
任务步不数停的那 80 步（first 是任务步）；这里凡是和步窗比的，都用逐步记录里谓词第一次成立的那一行（done_row）。
"""
from collections import Counter
from fractions import Fraction

import numpy as np

from cerebel.evaluation import feel_design as fd
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pause_stats as pt
from cerebel.evaluation import stopgo_b_stats as bs
from cerebel.evaluation.pause_design import leftover
from cerebel.evaluation.pickwait_stats import quat_turn

FED = ("objects", "sites", "fixture", "proprio", "instruction")
KINDS = ("抬离", "先做成", "提早结束", "都没有")
SWAPPED, FAR, OFF = None, "挪太多", "开关关着"
MM = 50.0                                                           # 平移命令 1.0 = 50 毫米


# ======================================================================
# 核对
# ======================================================================
def as_c(r):
    """E 停和续的走法同 C：借 pause_stats 的核法，那边只认得 A～D。"""
    m = r["meta"]
    return dict(r, meta=dict(m, arm={"E": "C"}.get(m["arm"], m["arm"]), t=None if m["arm"] == "A" else m["t"]))


def drift(r):
    """停以前最后一帧和继续那一刻，手挪了多少毫米、转了几度，从 State 另算。"""
    t, e = r["meta"]["t"], r["meta"]["t"] + fd.HOLD
    P, Q = r["state_eef_pos"], r["state_eef_quat"]
    return 1000 * float(np.linalg.norm(P[e] - P[t])), float(np.degrees(np.linalg.norm(quat_turn(Q[e], Q[t]))))


def one_check(w, r, fresh):
    """一个记录自己前后对得上 → 问题。"""
    bad, m = [], r["meta"]
    say = lambda what, d: bad.append(f"{w} {what}：{d}") if d else None
    say("自己对不上", pt.self_check(as_c(r)))
    if bad:
        return bad
    T, t = len(r["action_cmd"]), m["t"]
    say("种子", [] if m["samples"][0]["noise"] == fresh[m["seed"]] else ["第一次采样的随机流不是这个种子的"])
    told = [(x["step"], x["kind"]) for x in m["events"] if x["kind"] != "stalled"]
    want = ([(t, "paused"), (t + fd.HOLD, "unpaused")] if w in "CE" else []) + [(T, m["finish"])]
    say("报的事", [] if told == want and [(x["step"], x["kind"]) for x in m["layer"]] == want[:-1] else [told, want])
    # 每次采样喂的都记了；换过的只许是 E 继续以后的那一次
    lent = [x["step"] for x in m["feeds"] if x["lent"]]
    say("喂的", [] if [x["step"] for x in m["feeds"]] == [x["step"] for x in m["samples"]] else ["记下的次数和采样的对不上"])
    if w in "CE":
        k, gap = pt.hold_gap(as_c(r))
        say("停住的命令", [] if k == fd.HOLD and gap < pt.TOL else [f"{k} 步，最大差 {gap:.1e}"])
        mm, deg = drift(r)
        over = mm > 1000 * m["far"] or deg > m["turn"]
        why = FAR if over else OFF if w == "C" else SWAPPED
        s = m["stops"]
        say("记的停", [] if len(s) == 1 and (s[0]["step"], s[0]["phase"], s[0]["kept"], s[0]["used"], s[0]["why"]) == (t, "act", True, why is SWAPPED, why) and abs(s[0]["mm"] - mm) < 1e-6 and abs(s[0]["deg"] - deg) < 1e-6 else [s, mm, deg, why])
        say("换过的采样", [] if lent == ([t + fd.HOLD + 1] if why is SWAPPED else []) else [lent])
    else:
        say("没有停过，却记了停或者换了", [m["stops"], lent] if m["stops"] or lent else [])
    # 重算的那一口：另存的整口和实发的一样
    full = [f"fed_{k}" for k in (*FED, "action")]
    if w == "A":
        say("另存的", [k for k in full if k in r])
    else:
        a = t + (fd.HOLD if w in "CE" else 0)
        n = min(fd.CHUNK, T - a)
        say("另存的", [k for k in full if k not in r] or ([] if r["fed_action"].shape == (fd.CHUNK, 7) and hs.same(r["fed_action"][:n], r["action_policy"][a:a + n]) and any(x["step"] == a + 1 for x in m["samples"]) else ["整口动作和下发的不同"]))
    return bad


def group_check(R, U, on, fresh):
    """同一个编号的几支 {支: 记录} → (数了多少, 问题)。U：重新生成的随机表；on：存盘的分母里有没有它。"""
    a, n, bad = R["A"], Counter(), []
    say = lambda what, d: bad.append(f"{what}：{d}") if d else None
    m = a["meta"]
    k, t = m["instr"], 1 + int(np.floor(U[m["instr"], m["episode"]] * fd.CAPS[m["instr"]]))
    say("停点", [] if all(r["meta"]["t"] == t for r in R.values()) else [t, {w: r["meta"]["t"] for w, r in R.items()}])
    due = bs.first_of(a) is None or bs.first_of(a) > t
    say("分母", [] if due == on and set(R) == {"A", *(fd.arms(k) if due else ())} else [f"到点还在做：{due}，存盘的 {on}，跑了 {sorted(R)}"])
    for w, r in R.items():
        bad += one_check(w, r, fresh)
    if bad or not due:
        return n, bad
    c, e = R["C"], R["E"]
    for w in sorted(set(R) - {"A"}):
        before = lambda x, key: [y for y in x["meta"][key] if y["step"] <= t]
        say(f"前缀 {w} 对 A", pt.prefix(R[w], a, t) + [key for key in ("samples", "feeds") if before(R[w], key) != before(a, key)])
        n["prefix"] += t
    say("停的 80 步 E 对 C", pt.prefix(e, c, t + fd.HOLD))
    n["hold"] += fd.HOLD
    noise = [[x["noise"] for x in r["meta"]["samples"]] for r in R.values()]
    j = min(map(len, noise))
    say("随机流", [] if all(x[:j] == noise[0][:j] for x in noise) else ["第几次采样相同，随机流却不同"])
    again = {w: next((x["noise"] for x in R[w]["meta"]["samples"] if x["step"] == t + 1 + (fd.HOLD if w != "D" else 0)), None) for w in set(R) - {"A"}}
    say("随机流", [] if None not in again.values() and len(set(again.values())) == 1 else ["重算那一次的随机流不同，或者不在那一步"])
    n["noise"] += j
    if "D" in R and leftover(t) == 0:
        j, x = pt.whole(R["D"], a)
        say("没有剩下的动作，D 应当和 A 整条相同", x)
        n["whole"] += j
        n["D 和 A 整条相同"] += 1
    if not e["meta"]["stops"][0]["used"]:
        say("没有换的 E，应当和 C 整条相同", alike(e, c))
        n["没有换的"] += 1
    return n, bad


def alike(e, c):
    """没有换的那一局，E 和 C 整条一样，喂的也一样。"""
    j, x = pt.whole(e, c)
    return x + ([] if [{**y} for y in e["meta"]["feeds"]] == [{**y} for y in c["meta"]["feeds"]] and all(hs.same(e[f"fed_{k}"], c[f"fed_{k}"]) for k in (*FED, "action")) else ["喂的"])


NEW = ("feeds", "stops", "far", "turn")
SKIP = ("git_commit", "batch", "seconds", "pid")


def same_as_old(rec, old):
    """33 个回归：和旧记录逐列相同，提交号、批次名、用时、进程号、新加的列除外 → 不同的。"""
    a, b = rec["meta"], old["meta"]
    d = [k for k in old if k != "meta" and (k not in rec or rec[k].dtype != old[k].dtype or rec[k].shape != old[k].shape or rec[k].tobytes() != old[k].tobytes())]
    d += [k for k in rec if k not in old and not k.startswith("fed_")]
    return d + [k for k in sorted(set(a) | set(b)) if k not in (*SKIP, *NEW) and a.get(k) != b.get(k)]


# ======================================================================
# 数法
# ======================================================================
def done_row(r):
    """谓词第一次成立是第几个环境步（停的也数）；没有就是 None。"""
    hit = np.flatnonzero(r["own"] == 1)
    return int(hit[0]) + 1 if len(hit) else None


def touching(r):
    """哪几步里（任何一小步）夹爪碰过盘子。"""
    names, B = r["cap_bodies"].tolist(), r["cap_contact_body"]
    grip, plate = (np.array([f(x) for x in names]) for f in (lambda x: x.startswith("gripper0"), lambda x: x == f"{fd.PLATE}_main"))
    hit = grip[B[:, 0]] & plate[B[:, 1]] | grip[B[:, 1]] & plate[B[:, 0]] if len(B) else np.zeros(0, bool)
    return {int(s) + 1 for s in r["cap_contact_step"][hit]}


def lifted(r, a):
    """第 a 步以后 60 步以内、第一次做成以前，手比第 a 步升高 3 厘米以上，而且这一步和前两步（都在 a 以后）没碰着盘子 → KINDS 里的一个。"""
    z, hit, ok, T = r["state_eef_pos"][:, 2], touching(r), done_row(r), len(r["own"])
    last = min(a + fd.WINDOW, T, T if ok is None else ok - 1)
    if any(z[s] - z[a] > fd.UP and not hit & {s - 2, s - 1, s} for s in range(a + 3, last + 1)):
        return KINDS[0]
    return KINDS[1] if ok is not None and ok <= a + fd.WINDOW else KINDS[2] if T < a + fd.WINDOW else KINDS[3]


def bent_again(r):
    """停的时候弹开的那根手指，继续以后第几步走回一半。停的时候变了不到 1 毫米 → "没弹开"；60 步以内、第一次做成以前没有 → "没有"。"""
    q, t, ok, T = r["state_gripper_qpos"], r["meta"]["t"], done_row(r), len(r["own"])
    e, d = t + fd.HOLD, np.abs(q[t + fd.HOLD] - q[t])
    j = int(np.argmax(d))
    if d[j] < fd.BACK:
        return "没弹开"
    last = min(e + fd.WINDOW, T, T if ok is None else ok - 1)
    return next((s - e for s in range(e + 1, last + 1) if (q[s, j] - q[e, j]) / (q[t, j] - q[e, j]) >= 0.5), "没有")


def slid(r):
    """停的时候东西自己挪了多少：最多的那样，毫米。"""
    t, p = r["meta"]["t"], r["state_obj_pos"]
    d = np.linalg.norm(p[t + fd.HOLD] - p[t], axis=1)
    return [1000 * float(d.max()), r["meta"]["state_objects"][int(d.argmax())]]


def went(r, a):
    """第一口 8 步里，手和盘子沿 +y 实际各走了多少毫米；不足 8 步的照走了的算，写明几步。"""
    n, i = min(fd.CHUNK, len(r["own"]) - a), r["meta"]["state_objects"].index(fd.PLATE)
    go = lambda p: 1000 * float(p[a + n, 1] - p[a, 1])
    return {"n": n, "hand": go(r["state_eef_pos"]), "plate": go(r["state_obj_pos"][:, i])}


def row_of(R):
    """一个编号一行。"""
    m = R["A"]["meta"]
    k, t, first = m["instr"], m["t"], {w: bs.first_of(r) for w, r in R.items()}
    row = {"instr": k, "episode": m["episode"], "start": m["start"], "t": t, "alive": first["A"] is None or first["A"] > t, "touch": k == fd.PUSH and t in touching(R["A"]), "first": first, "success": {w: f is not None and f <= fd.MAX_TASK for w, f in first.items()}}
    if not row["alive"]:
        return row
    s, at = R["E"]["meta"]["stops"][0], {"C": t + fd.HOLD, "E": t + fd.HOLD, "D": t}
    more = [w for w in "CDE" if w in R]
    row.update(mm=s["mm"], deg=s["deg"], used=s["used"], why=s["why"], slid=slid(R["C"]), chunk={w: (MM * R[w]["fed_action"][:, :3].astype(np.float64).sum(0)).tolist() for w in more}, bent={w: bent_again(R[w]) for w in "CE"})
    if k == fd.PUSH:
        row.update(gap={w: float(np.linalg.norm(np.subtract(row["chunk"][w], row["chunk"]["D"]))) for w in "CE"}, went={w: went(R[w], at[w]) for w in more}, lift={w: lifted(R[w], at[w]) for w in more})
    return row


# ======================================================================
# 判据、预测、读法
# ======================================================================
def picks():
    return np.random.default_rng(fd.CI_SEED).integers(0, fd.STARTS, (fd.DRAWS, len(fd.CAPS), fd.STARTS))


def contrast(rows, a, b, pick, instr, use=lambda r: True):
    """a − b：到点还在做、而且 use 的那些。每条指令内按起点整簇重抽，再等权平均。一条都没有 → None。"""
    g = [dict(r, alive=r["alive"] and use(r)) for r in rows]
    return bs.contrast(g, a, b, pick, list(instr)) if all(any(r["alive"] for r in g if r["instr"] == k) for k in instr) else None


contact = lambda r: r["touch"]
free = lambda r: not r["touch"]
half = lambda x: float(np.median(x)) if len(x) else None


def pushes(rows):
    """接触组里三件事并排，和只描述的几样。"""
    g = [r for r in rows if r["alive"] and r["instr"] == fd.PUSH and r["touch"]]
    full = {w: [r["went"][w] for r in g if r["went"][w]["n"] == fd.CHUNK] for w in "CDE"}
    pair = [r["went"]["E"]["plate"] - r["went"]["C"]["plate"] for r in g if r["went"]["E"]["n"] == r["went"]["C"]["n"] == fd.CHUNK]
    back = {w: [r["bent"][w] for r in g] for w in "CE"}
    return {"n": len(g), "gap": {w: {"half": half([r["gap"][w] for r in g]), "nine": float(np.quantile([r["gap"][w] for r in g], 0.9)) if g else None, "wide": sum(r["gap"][w] >= 200 for r in g)} for w in "CE"}, "toward": {w: half([r["chunk"][w][1] for r in g]) for w in "CDE"},
            "went": {w: {"n": len(full[w]), "hand": half([x["hand"] for x in full[w]]), "plate": half([x["plate"] for x in full[w]])} for w in "CDE"}, "short": [[r["episode"], w, r["went"][w]["n"]] for r in g for w in "CDE" if r["went"][w]["n"] < fd.CHUNK], "plate E-C": half(pair), "pairs": len(pair),
            "lift": {w: {k: sum(r["lift"][w] == k for r in g) for k in KINDS} for w in "CDE"}, "bent": {w: {"没弹开": back[w].count("没弹开"), "没有": back[w].count("没有"), "有": sum(isinstance(x, int) for x in back[w]), "half": half([x for x in back[w] if isinstance(x, int)])} for w in "CE"}}


def tests(rows):
    pick, six = picks(), [fd.PUSH]
    T = {"E-C 接触组": contrast(rows, "E", "C", pick, six, contact), "E-D 接触组": contrast(rows, "E", "D", pick, six, contact), "D-C 接触组": contrast(rows, "D", "C", pick, six, contact), "E-C 没碰着": contrast(rows, "E", "C", pick, six, free), "D-C 没碰着": contrast(rows, "D", "C", pick, six, free),
         "E-C 全部": contrast(rows, "E", "C", pick, six), "E-D 全部": contrast(rows, "E", "D", pick, six), "D-C 全部": contrast(rows, "D", "C", pick, six), "E-C 另十条": contrast(rows, "E", "C", pick, fd.REST)}
    main, rest, gate = T["E-C 接触组"], T["E-C 另十条"], T["E-C 全部"]
    n = main["n"] if main else 0
    enough = n >= fd.ENOUGH
    dc = T["D-C 接触组"]
    share = float(Fraction(*main["exact"]) / Fraction(*dc["exact"])) if enough and dc["ci"][0] > 0 else None
    on = [r for r in rows if r["alive"]]
    return {"pairs": T, "contact": n, "enough": enough, "main": main["ci"][0] > 0 if enough else None, "rest": bool(100 * rest["ci"][0] > fd.MARGIN), "gate": bool(gate["diff"] > 0), "share": share,
            "before": {k: sum(not r["alive"] for r in rows if r["instr"] == k) for k in range(len(fd.CAPS))}, "total": {k: sum(r["instr"] == k for r in rows) for k in range(len(fd.CAPS))}, "A": {k: sum(r["success"]["A"] for r in on if r["instr"] == k) for k in range(len(fd.CAPS))},
            "kept out": [[r["instr"], r["episode"], r["mm"], r["deg"]] for r in on if not r["used"]], "most": {"mm": max(r["mm"] for r in on), "deg": max(r["deg"] for r in on)}, "stops": len(on), "slid": {"20": sum(r["slid"][0] >= 20 for r in on), "half": half([r["slid"][0] for r in on]), "most": max(r["slid"][0] for r in on)}}


def verdict(T):
    """主判据怎么说。"""
    return "证据不够，不判" if T["main"] is None else "过" if T["main"] else "没过"


def predictions(T, H):
    """按点估计、不舍入判，区间含两端。→ [[谁, 内容, 数, 判定]]。"""
    P = {k: 100 * Fraction(*v["exact"]) for k, v in T["pairs"].items() if v}
    say, num = lambda x: "成立" if x else "不成立", lambda v: "—" if v is None else f"{float(v):+.2f}"
    ok = lambda v, a, b: v is not None and Fraction(a) <= Fraction(v) <= Fraction(b)
    n, main, two = H["n"], T["main"] is True, T["rest"]
    part = lambda x: Fraction(100 * x, n or 1)
    lift, gap, plate = {w: H["lift"][w]["抬离"] for w in "CDE"}, {w: H["gap"][w]["wide"] for w in "CE"}, H["plate E-C"]
    a, d, r, g = (P.get(k) for k in ("E-C 接触组", "E-D 接触组", "E-C 另十条", "E-C 全部"))
    words = {True: "第二条过", False: "第二条没过"}[two]
    return [["Claude 1", "主判据过，接触组 E − C 在 +8～+24 之间", f"{num(a)}，{verdict(T)}", say(main and ok(a, 8, 24))],
            ["Claude 2", "接触组 E − D 在 −12～+4 之间", num(d), say(ok(d, -12, 4))],
            ["Claude 3", "接触组里手抬离盘子的，E 不超过 28%", f"{lift['E']}/{n} = {float(part(lift['E'])):.1f}%（C {lift['C']}，D {lift['D']}）", say(part(lift["E"]) <= 28)],
            ["Claude 4", "别的 10 条 E − C 在 −2～+2.5 之间，第二条过", f"{num(r)}，{words}", say(two and ok(r, -2, "5/2"))],
            ["Claude 5", "接触组里第一口和 D 差 200 毫米以上的，E 不超过 1%，C 在 20%～50% 之间", f"E {gap['E']}/{n}，C {gap['C']}/{n} = {float(part(gap['C'])):.1f}%", say(part(gap["E"]) <= 1 and ok(part(gap["C"]), 20, 50))],
            ["Claude 6", "接触组里第一口 8 步盘子沿 +y 实际走的，E − C 逐对的中位在 +6～+16 毫米之间", "—" if plate is None else f"{plate:+.2f} 毫米（{H['pairs']} 对）", say(ok(plate, 6, 16))],
            ["Astra 1", "主判据过，接触组 E − C 在 +7～+19 之间", f"{num(a)}，{verdict(T)}", say(main and ok(a, 7, 19))],
            ["Astra 2", "接触组 E − D 在 −16～−2 之间", num(d), say(ok(d, -16, -2))],
            ["Astra 3", "接触组里第一口 8 步盘子沿 +y 实际走的，E − C 逐对的中位在 +2～+15 毫米之间", "—" if plate is None else f"{plate:+.2f} 毫米", say(ok(plate, 2, 15))],
            ["Astra 4", "别的 10 条等权 E − C 在 −2.5～+2 之间，第二条过", f"{num(r)}，{words}", say(two and ok(r, "-5/2", 2))],
            ["Astra 5", "#6 全部到点还在做的，E − C 在 +2～+12 之间", num(g), say(ok(g, 2, 12))]]


def reading(T):
    """第 7 节，事先说好怎么读。"""
    if T["main"] is None:
        return ["接触组不到 150 对", "证据不够，不判"]
    if not T["main"]:
        return ["主判据没过", "没过就是没过，E − C 是正的也一样，不加回合，不改判据。想推、推到、做成三样并着看，再写明区间有多宽；第一口像 D，也不能就此说坏在松了劲"]
    if not T["rest"]:
        return ["主判据过，第二条没过", "不装。也不许只给推盘子开，那就成了专门为盘子做的"]
    return ["两条都过，那道门也过", "可以提议把它做成开关，默认仍关。由 Jingqi 定"] if T["gate"] else ["两条都过，那道门没过", "如实报，先不提议装"]


def report(rows):
    T, H = tests(rows), pushes(rows)
    return {"tests": T, "push": H, "passed": bool(T["main"] and T["rest"]), "predictions": predictions(T, H), "read": reading(T)}


def numbers(rep):
    """报表里的数，摊平成 {名字: 数}：另写的脚本从原始记录重算，要全都对得上。"""
    T, H, out = rep["tests"], rep["push"], {"过没过": rep["passed"], "主判据": verdict(rep["tests"]), "第二条": rep["tests"]["rest"], "那道门": rep["tests"]["gate"], "追回几成": rep["tests"]["share"], "接触组": rep["tests"]["contact"]}
    for p, v in T["pairs"].items():
        if v is None:
            continue
        a, b = p.split()[0].split("-")
        out.update({f"{p} {k}": v[k] for k in ("n", a, b, "lost", "won", "diff")} | {f"{p} lo": v["ci"][0], f"{p} hi": v["ci"][1]})
        for i, c in v["each"].items():
            out.update({f"{p} #{i} {k}": c[k] for k in ("n", a, b, "lost", "won", "diff", "p")} | {f"{p} #{i} lo": c["ci"][0], f"{p} #{i} hi": c["ci"][1]})
    out.update({f"{y} #{k}": v for y in ("before", "total", "A") for k, v in T[y].items()})
    out.update({"没换的": len(T["kept out"]), "停过": T["stops"], "手最多挪": T["most"]["mm"], "手最多转": T["most"]["deg"], "东西挪 2 厘米以上": T["slid"]["20"], "东西挪 中位": T["slid"]["half"], "东西挪 最多": T["slid"]["most"]})
    out.update({f"差 {w} {k}": v for w, x in H["gap"].items() for k, v in x.items()} | {f"往前 {w}": v for w, v in H["toward"].items()} | {f"走了 {w} {k}": v for w, x in H["went"].items() for k, v in x.items()})
    out.update({"不足 8 步": len(H["short"]), "盘子 E-C": H["plate E-C"], "盘子 对": H["pairs"]} | {f"抬离 {w} {k}": v for w, x in H["lift"].items() for k, v in x.items()} | {f"顶弯 {w} {k}": v for w, x in H["bent"].items() for k, v in x.items()})
    return out | {f"预测 {w}": v for w, _, _, v in rep["predictions"]}


# ======================================================================
# 报表
# ======================================================================
def lines(rep):
    from cerebel.evaluation.pause_design import SHORT
    T, H, out = rep["tests"], rep["push"], []
    M, N = T["pairs"], fd.ARM_NAMES
    pct, ci, mm = lambda v: f"{100 * v:+.1f}", lambda c: f"{100 * c[0]:+.1f}～{100 * c[1]:+.1f}", lambda v: "—" if v is None else f"{v:.1f}"

    def line(p, name):
        v, (a, b) = M[p], p.split()[0].split("-")
        if v is None:
            return [name, 0, *["—"] * 6]
        e = v["each"][fd.PUSH]["p"] if set(v["each"]) == {fd.PUSH} else None
        return [name, v["n"], f"{v[a]} / {v[b]}", pct(v["diff"]), ci(v["ci"]), v["lost"], v["won"], "—" if e is None else f"{e:.4f}"]
    head = ["", "几对", "前者 / 后者做成", "差（百分点）", "95% 区间", "后者成、前者没成", "前者成、后者没成", "McNemar"]
    out += ["## 判据", "", *hs.table(["", "结果"], [["主判据：#6 接触组，E − C 的区间下界 > 0", f"**{verdict(T)}**"], ["第二条：别的 10 条等权，E − C 的区间下界 > −5", f"**{'过' if T['rest'] else '没过'}**"], ["那道门：#6 全部到点还在做的，E − C > 0", "过" if T["gate"] else "没过"], ["怎么读", "：".join(rep["read"])]])]
    out += [*hs.table(head, [line("E-C 接触组", "接触组：新的继续 − 现在的继续"), line("E-C 另十条", "别的 10 条，等权"), line("E-C 全部", "#6 全部到点还在做的")])]
    out += ["## 预测", "", *hs.table(["", "内容", "数", "判定"], rep["predictions"])]
    out += [f"## 接触组 {H['n']} 对：想推、推到了、做成了，并排（中位，毫米）", "", *hs.table(["", *(N[w] for w in "CDE")], [["第一口命令往前（+y）", *(mm(H["toward"][w]) for w in "CDE")], ["第一口命令和 D 差多少，中位 / 九成", *(("—" if w == "D" else f"{mm(H['gap'][w]['half'])} / {mm(H['gap'][w]['nine'])}") for w in "CDE")], ["其中差 200 毫米以上的", *(("—" if w == "D" else H["gap"][w]["wide"]) for w in "CDE")],
                 ["这 8 步手实际往前", *(mm(H["went"][w]["hand"]) for w in "CDE")], ["这 8 步盘子实际往前", *(mm(H["went"][w]["plate"]) for w in "CDE")], ["走满 8 步的", *(H["went"][w]["n"] for w in "CDE")], ["做成", *(M["E-C 接触组"][w] if w != "D" and M["E-C 接触组"] else M["D-C 接触组"]["D"] if M["D-C 接触组"] else "—" for w in "CDE")]])]
    out += [f"盘子这 8 步实际往前，E − C 逐对作差的中位 {mm(H['plate E-C'])} 毫米（{H['pairs']} 对）。不足 8 步就结束的 {len(H['short'])} 个：" + ("、".join(f"{e} 号 {w} 走了 {n} 步" for e, w, n in H["short"]) or "没有") + "。", ""]
    out += ["## #6 的几个差（只描述，除了上面判的）", "", *hs.table(head, [line("E-D 接触组", "接触组：E − D"), line("D-C 接触组", "接触组：D − C"), line("E-C 没碰着", "没碰着的：E − C"), line("D-C 没碰着", "没碰着的：D − C"), line("E-D 全部", "全部：E − D"), line("D-C 全部", "全部：D − C")])]
    out += ["追回了几成，(E − C) ÷ (D − C)：" + ("D − C 的区间下界不大于 0，或者对数不够，不算这个数" if T["share"] is None else f"{100 * T['share']:.0f}%") + "。", ""]
    out += ["## 手抬离盘子（只描述）：继续以后 60 步以内、第一次做成以前", "", *hs.table(["", *KINDS], [[N[w], *(H["lift"][w][k] for k in KINDS)] for w in "CDE"])]
    out += ["## 手指又被顶弯（只描述，接触组）", "", *hs.table(["", "停的时候没弹开", "60 步以内没有回到一半", "回到一半的", "第几步，中位"], [[N[w], H["bent"][w]["没弹开"], H["bent"][w]["没有"], H["bent"][w]["有"], mm(H["bent"][w]["half"])] for w in "CE"])]
    E, rows = M["E-C 另十条"]["each"] | (M["E-C 全部"]["each"] if M["E-C 全部"] else {}), []
    for k in range(len(fd.CAPS)):
        c = E.get(k)
        rows.append([f"#{k} {SHORT[k]}", T["total"][k], T["before"][k], c["n"], T["A"][k], c["C"], c["E"], pct(c["diff"]), ci(c["ci"]), c["lost"], c["won"], f"{c['p']:.3f}"] if c else [f"#{k} {SHORT[k]}", T["total"][k], T["before"][k], 0, *["—"] * 8])
    out += ["## 每条指令（只描述，没有做多重比较校正）", "", *hs.table(["指令", "跑了", "喊停以前已做完", "到点还在做", "不停", "现在的继续", "新的继续", "E − C", "区间", "丢几个", "救回几个", "McNemar"], rows)]
    out += ["## 停的时候", "", f"停过 {T['stops']} 次。没换成的（挪太多）{len(T['kept out'])} 次" + ("：" + "、".join(f"#{k} {e} 号 {a:.1f} 毫米、{b:.1f} 度" for k, e, a, b in T["kept out"]) if T["kept out"] else "") + f"。手停完和停以前比，最多挪 {T['most']['mm']:.1f} 毫米、转 {T['most']['deg']:.1f} 度。",
            f"没有人动，东西自己挪了 2 厘米以上的 {T['slid']['20']} 次，中位 {T['slid']['half']:.2f} 毫米，最多 {T['slid']['most']:.1f} 毫米。照报，不拿它挑人。", ""]
    return out


if __name__ == "__main__":
    from cerebel.evaluation import feel_synth
    feel_synth.main()
