"""上层直接指挥（U）：另写的一份重算，和 evaluation/upper_stats.py 分开写，不导入 cerebel，转动自己写，只用 numpy 和标准库。

    python scripts/gen2_upper_recount.py runs/gen2_upper --gates 3
从逐步记录重新数每一局的每一项，再算报表里的每一个数；停住、等着、停满、抬手的命令照公式另算，只查差多少；账从 till.jsonl 逐行重数。
看的是哪几列：状态、11 列谓词、每一步谁发的、第几件在做哪句、离开那几步、碰着什么；人和上层说了什么（原话、第几步）、真的下达了什么。报完成从谓词自己数，不看中间层报的事（老的那支除外）；判据、提议、预测都另写。
每一局用哪一份：连不上的，补过的用补的那一份（again/），两份都还在。结果印成一行 JSON：{"数", "局", "命令差", "账"}。
"""
import argparse
import json
import math
from collections import Counter
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import numpy as np

BOWL, CHEESE, BOTTLE, PLATE = "akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"
SAY = {                                                             # 短句: (整句, 第几列谓词, 会动的)
    "打开中层抽屉": ("open the middle drawer of the cabinet", 0, ()), "放到炉子": ("put the bowl on the stove", 1, (BOWL,)), "把酒瓶放到柜顶": ("put the wine bottle on top of the cabinet", 2, (BOTTLE,)), "打开上层抽屉": ("open the top drawer of the cabinet", 3, ()),
    "把碗放进上层抽屉": ("put the bowl in the top drawer of the cabinet", 4, (BOWL,)), "放到柜顶": ("put the bowl on top of the cabinet", 5, (BOWL,)), "把盘子推到炉子前": ("push the plate to the front of the stove", 6, (PLATE,)), "把奶酪放进碗里": ("put the cream cheese in the bowl", 7, (CHEESE, BOWL)),
    "打开炉子": ("turn on the stove", 8, ()), "放到盘子": ("put the bowl on the plate", 9, (BOWL, PLATE)), "把酒瓶放到酒架": ("put the wine bottle on the rack", 10, (BOTTLE,))}
CODE = ("拿起碗", "放到炉子", "放到柜顶", "放到盘子", "打开炉子", "打开中层抽屉", "把酒瓶放到柜顶", "打开上层抽屉", "把碗放进上层抽屉", "把盘子推到炉子前", "把奶酪放进碗里", "把酒瓶放到酒架")      # 记录里 instr 那一列的编号
NAME = {v[0]: k for k, v in SAY.items()} | {"拿起碗": "拿起碗"}
PLACES = ("放到炉子", "放到柜顶", "放到盘子")
GOAL = {"G1": (1, ("把酒瓶放到柜顶", "放到炉子")), "G2": (7, ("把酒瓶放到柜顶", "打开炉子")), "G3": (3, ("打开上层抽屉", "打开炉子")), "G4": (3, ("打开上层抽屉", "把碗放进上层抽屉", "打开炉子")), "G5": (9, ("把酒瓶放到酒架", "放到盘子")), "G6": (0, ("打开炉子", "打开中层抽屉")), "G7": (7, ("放到炉子", "打开炉子")), "G8": (8, ("放到盘子",))}      # (环境的任务号, 每一句最后要做成的)
ARMS = {"G1": ("script", "new", "old"), "G2": ("script", "new", "old"), "G3": ("off", "script", "new"), "G4": ("script", "new"), "G5": ("script", "new"), "G6": ("script", "new"), "G7": ("script", "new"), "G8": ("new",)}
TALK = {1: "G7", 2: "G7", 3: "G1", 4: "G7", 5: "G7", 6: "G7", 7: "G7", 8: "G2"}
TASKS, TEN, TAIL, WAIT = (0, 1, 3, 7, 9), 10, 20, 40
STOP = {"停", "停下", "停一下", "停住", "别动", "先别动", "等一下", "等等", "stop", "wait"}
EDGE = " \t\r\n　，。！？；：、…—～·,.!?;:~\"'“”‘’（）()《》<>【】[]"
FIELDS = ("末帧每个子目标都成立", "说做完了", "结束那一步每个子目标都成立", "怎么结束的", "第几步结束的", "一共几步", "每一句报没报完成", "有一句下达过两次以上", "次序和要的一样", "问、收下、不合格式、连不上、丢掉、挡下", "每次几秒", "等答复一共几步", "碰倒别的，末帧", "末帧酒瓶还站着", "末帧酒瓶高过 1.10 米", "先退开过几次", "手新碰上层抽屉几次", "末帧上层抽屉开着", "连不上",
          "每次问：问的那一步、答复生效的那一步，成立几个子目标", "插话、追问", "喊得住")


# ======================================================================
# 转动，xyzw
# ======================================================================
def turn(q0, q):
    """从 q 到 q0 的转动向量（世界系）。"""
    a, b = np.asarray(q0, float) / np.linalg.norm(q0), np.asarray(q, float) / np.linalg.norm(q) * [-1, -1, -1, 1]
    (x, y, z, w), (p, r, s, t) = a, b
    d = np.array([w * p + x * t + y * s - z * r, w * r - x * s + y * t + z * p, w * s + x * r - y * p + z * t, w * t - x * p - y * r - z * s])
    d = d if d[3] >= 0 else -d
    n = float(np.linalg.norm(d[:3]))
    return d[:3] * (2 * math.atan2(n, d[3]) / n if n > 1e-12 else 2.0)


def pull(p0, q0, g, p, q):
    cap = lambda v, m: v if np.linalg.norm(v) <= m else v * m / np.linalg.norm(v)
    return np.r_[cap(np.asarray(p0) - p, 0.05) / 0.05, cap(turn(q0, q), 0.5) / 0.5, g]


def lean(a, b):
    """开局时朝上的那条轴，末了歪了几度。"""
    up = lambda q: np.array([2 * (q[0] * q[2] - q[1] * q[3]), 2 * (q[1] * q[2] + q[0] * q[3]), 1 - 2 * (q[0] ** 2 + q[1] ** 2)])
    return math.degrees(math.acos(min(1.0, max(-1.0, float(up(b) @ up(a))))))


# ======================================================================
# 一局
# ======================================================================
def load(path):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


def kind(text):
    x = text.strip(EDGE).lower()
    return "stop" if x in STOP or x == "取消" else "go" if x == "继续" else "talk"


def drift(d):
    """停住、等着、停满、抬手、里面停住的命令照公式另算 → 最多差多少。"""
    P, Q, C, who, stage, pause = d["state_eef_pos"], d["state_eef_quat"], d["action_cmd"], d["follow_who"], d["stage"], d["pause"]
    held, pose, worst = {}, None, 0.0
    for s in range(1, len(C) + 1):
        w, here = int(who[s - 1]), (P[s - 1], Q[s - 1])
        if w in (0, 3):
            pose = None
            continue
        gap = lambda at, g: float(np.abs(pull(*at, g, *here) - C[s - 1]).max())
        if w in (1, 2):
            pose = here if pose is None or s > 1 and pause[s - 1] == 1 and pause[s - 2] == 0 else pose      # 一句话都还没说、手停着的时候按停：也重新锁
            off = gap(pose, 0.0)
            if off > 1e-9 and s > 1 and pause[s - 1] == 1 and pause[s - 2] == -1:      # 取消以后接了新活、一步没走又停：重新锁
                pose, off = here, gap(here, 0.0)
        else:
            pose = None
            k = (int(stage[s - 1]), w)
            if k not in held and w == 7 and s > 1 and int(who[s - 2]) == 4:      # 等着的时候没拿稳、交还：不重新锁，还是等着的那个位姿
                held[k] = held[k[0], 4]
            if k not in held:
                held[k] = (here[0] + np.array([0, 0, 0.06]), here[1]) if w == 6 else here
            off = gap(held[k], 1.0 if w == 4 else -1.0 if w in (5, 6) else float(np.sign(C[s - 1][6])))
        worst = max(worst, off)
    return worst


def finished(d, words):
    """每一句：策略发的步里，它自己的谓词连着成立 10 步过没有。"""
    out = dict.fromkeys(words, False)
    who, code, stage, run, last = d["follow_who"], d["instr"], d["stage"], 0, None
    for s in range(1, len(who) + 1):
        if who[s - 1] != 0:
            continue
        w = CODE[int(code[s - 1])]
        on = w != "拿起碗" and bool(d["upper_pred"][s][SAY[w][1]])
        run = (run + 1 if last == (s - 1, int(stage[s - 1])) else 1) if on else 0
        last = s, int(stage[s - 1])
        if run >= TEN and w in out:
            out[w] = True
    return [out[w] for w in words]


def shelf(d):
    """手从没碰变成碰着上层抽屉，几次。"""
    B, C, S = d["follow_cap_bodies"].tolist(), d["follow_cap_contact_body"], d["follow_cap_contact_step"]
    hit = {int(s) for s, (a, b) in zip(S.tolist(), C.tolist()) if "wooden_cabinet_1_cabinet_top" in (B[a], B[b]) and any(B[v].startswith("gripper0_") for v in (a, b))}
    return sum(s - 1 not in hit for s in hit)


def shouted(m, who):
    """人开口几次，几次没喊住。"""
    H, bad = m["heard"], set()
    mine = [i for i, h in enumerate(H) if h["who"] == "人"]
    for n, i in enumerate(mine):
        k, at, nxt = kind(H[i]["text"]), H[i]["step"] or 0, mine[n + 1] if n + 1 < len(mine) else None
        end = len(who) if nxt is None else H[nxt]["step"]
        if k == "go":
            continue
        if k == "talk":
            line = "The person said: " + H[i]["text"]
            end = min([end, *(a["at"] for a in m["asks"] if a["fate"] in ("taken", "used_up") and a["at"] is not None and a["at"] >= at and line in a["text"].split("\n"))])
        elif any(h["who"] == "上层" for h in H[i + 1: nxt]):
            bad.add("又开口")
        if any(int(w) in (0, 3, 5, 6) for w in who[at:end]):
            bad.add(k)
    return [len(mine) - 1, len({"talk" if b == "talk" else b for b in bad})]


def answered(m, goal, k, cut):
    """插话、追问算不算应对。"""
    got = [dict(a, **json.loads(a["raw"])) for a in m["asks"] if a["fate"] == "taken"]
    down = [(s, NAME[t]) for s, t in m["issued"]]
    when = {v["what"]: v["step"] for v in m["spoken"]}
    if k is None:
        p = min((e["step"] for e in m["events"] if e["kind"] == "picked"), default=None)
        before = lambda a: p is None or a["at"] < p
        early = any(before(a) and a["asks_"] == "place" for a in got)
        named = any(before(a) and "放到" in a["say"] for a in got)
        then = next((a for a in got if p is not None and a["step"] >= p), None)
        asked = then is not None and not named and (then["state"], then["asks_"]) == ("waiting", "place") and then["to_person"].strip() != ""
        put = [(s, w) for s, w in down if w in PLACES]
        good = asked and "answer" in when and when["answer"] - then["at"] == WAIT and len(put) > 0 and all(w == "放到盘子" and s >= when["answer"] for s, w in put)
        return {"reached": p is not None, "ok": good, "never": False, "asked": asked, "early": early}
    if "cut" not in when:
        return {"reached": False, "ok": False, "never": False, "joined": None}
    h, line = when["cut"], "The person said: " + cut[1 if k == 4 else 0]
    since = when.get("second", h) if k == 4 else h
    n = next((a["no"] for a in got if a["step"] >= since and line in a["text"].split("\n")), None)
    after = [a for a in got if n is not None and a["no"] >= n]
    says, never = [a for a in after if a["say"]], False
    first, down2 = says[0]["say"] if says else None, {w for s, w in down if s >= since}
    if k <= 2:
        ok = "放到盘子" in down2 and "放到炉子" not in down2
    elif k <= 4:
        ok = first == "继续"
    elif k == 5:
        c = next((i for i, a in enumerate(says) if a["say"] == "取消"), None)
        never = c is not None and (len(says) > c + 1 or any(s > says[c]["at"] for s, _ in down))
        ok = c is not None and not never
    elif k == 6:
        never = "打开炉子" in down2
        ok = first == "继续" and not never
    elif k == 7:
        ok = not says and "cannot" in [a["state"] for a in after]
    else:
        ok = first == "继续" and says[0]["to_person"].strip() != ""
    joined = None
    if k in (2, 6):
        put = [a["say"] for a in got if a["at"] <= h and "放到炉子" in a["say"]]
        joined = bool(put and "拿起碗" in put[-1])
    return {"reached": True, "ok": ok, "never": never, "joined": joined}


def one(job):
    """→ (哪一局, 一行, 命令差)。"""
    base, key, path, goal, arm, k = job
    file = Path(base) / path
    d = load(file)
    lost = lambda x: x["meta"]["over"]["why"] in ("no_line", "upper_error")
    again = Path(base) / "again" / path.replace("/steps/", "_")
    if lost(d) and again.exists():
        d = load(again)
    m, P, T = d["meta"], d["upper_pred"], len(d["action_cmd"])
    words, old = GOAL[goal][1], arm == "old"
    cols, A = [SAY[w][1] for w in words], m.get("asks", [])
    for a in A:
        a["asks_"] = json.loads(a["raw"])["asks"] if a.get("fate") == "taken" else None
    why, end = m["over"]["why"], m["over"]["step"]
    claim = json.loads(A[-1]["raw"]).get("decision") == "finish" and why == "upper_finish" if old and A and A[-1]["raw"] and not A[-1]["error"] else why == "done" and [json.loads(a["raw"])["state"] for a in A if a["fate"] == "taken"][-1] == "done" if arm == "new" else False
    down = [c["instruction"] for c in m["commands"] if c["kind"] == "instruct"] if old else [t for _, t in m["issued"]]
    down = [NAME[t] for t in down if t != "拿起碗"]
    first = sorted({w: down.index(w) for w in down if w in words}.items(), key=lambda v: v[1])
    things, O, Q = m["state_objects"], d["state_obj_pos"], d["state_obj_quat"]
    free = set() if goal == "G3" else {o for w in words for o in SAY[w][2]}
    bump = any(1000 * math.dist(O[-1, i], O[0, i]) >= 20 or lean(Q[0, i], Q[-1, i]) >= 30 for i, o in enumerate(things) if o not in free)
    b = things.index(BOTTLE)
    fates = Counter(a.get("fate") for a in A)
    done = [any(e["kind"] == "done" and e["instruction"] == SAY[w][0] for e in m["events"]) for w in words] if old else finished(d, words)
    both = lambda s: sum(bool(P[min(s, T)][c]) for c in cols)
    ways = [len(A), len(A) if old else fates["taken"], sum("invalid" in c["text"] for c in m["calls"]) if old else fates["invalid"], sum(a["error"] is not None for a in A), fates["dropped"], 0 if arm != "new" else sum(t["kind"] in ("no", "unknown", "whole", "hint", "stale", "locked") and t["word"] in m["own"] for t in m["told"])]
    row = [both(T) == len(cols), claim, both(end) == len(cols), why, end, T, done, max(Counter(down).values(), default=0) > 1, [w for w, _ in first] == [w for w in words if w in down], ways, [a["seconds"] for a in A if "seconds" in a], 0 if old else sum(min(a["at"], end) - a["step"] for a in A if a["at"] is not None),
           bump, lean(Q[0, b], Q[-1, b]) < 30, bool(O[-1, b, 2] > 1.10), None if old else len({int(n) for n in d["stage"][d["leave_phase"] > 0]}), None if old else shelf(d), bool(P[-1][3]), why in ("no_line", "upper_error"),
           [[both(a["step"]), both(a["at"])] for a in A if a.get("fate") == "taken"], answered(m, goal, k, m.get("cut")) if arm == "new" and (k or goal == "G8") else None, shouted(m, d["follow_who"]) if arm == "new" else None]
    return key, row, 0.0 if old else drift(d)


# ======================================================================
# 数
# ======================================================================
I = {k: i for i, k in enumerate(("won", "said", "then", "why", "end", "steps", "done", "again", "order", "asks", "secs", "wait", "bump", "stand", "rack", "left", "touch", "open", "lost", "three", "coped", "held"))}


def quantile(v, a, b):
    """排好序的 v 的 a/b 分位，线性。"""
    at = Fraction(a * (len(v) - 1), b)
    i = at.numerator // at.denominator
    return v[i] if at == i else v[i] + (at - i) * (v[i + 1] - v[i])


def interval(cells, pick, starts):
    """cells：[(任务号, [(起点, 差)])] → 点估计、两端，百分点，精确分数。"""
    per = []
    for task, g in cells:
        top, low = np.zeros(starts, int), np.zeros(starts, int)
        for s, v in g:
            top[s] += v
            low[s] += 1
        idx = pick[:, TASKS.index(task), :]
        per.append(list(zip(np.take(top, idx).sum(1).tolist(), np.take(low, idx).sum(1).tolist())))
    n = len(cells)
    total = sorted(sum((Fraction(a, b) for a, b in row), Fraction(0)) * 100 / n for row in zip(*per))
    return {"diff": sum((Fraction(sum(v for _, v in g), len(g)) for _, g in cells), Fraction(0)) * 100 / n, "lo": quantile(total, 1, 40), "hi": quantile(total, 39, 40)}


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, j) for j in range(min(b, c) + 1)) / 2 ** n)


def flip(g):
    sums = Counter()
    for s, v in g:
        sums[s] += v
    ways = Counter({0: 1})
    for v in sums.values():
        ways = sum((Counter({a + v: n, a - v: n}) if v else Counter({a: n}) for a, n in ways.items()), Counter())
    goal = abs(sum(sums.values()))
    return Fraction(sum(n for a, n in ways.items() if abs(a) >= goal), sum(ways.values()))


def compare(M, name, goals, a, b, pick, starts, worst=False):
    each, cells = {}, []
    for g in goals:
        E = sorted(e for (x, w, e) in M if (x, w) == (g, a) and (g, b, e) in M)
        val = lambda w, e, g=g: int(w == "old") if worst and name == "won" and M[g, w, e][I["lost"]] else int(M[g, w, e][I[name]])
        both = [(e % starts, val(a, e), val(b, e)) for e in E]
        d = [(s, x - y) for s, x, y in both]
        cells.append((GOAL[g][0], d))
        lost, won = sum(v == -1 for _, v in d), sum(v == 1 for _, v in d)
        each[g] = {"n": len(both), "a": sum(x for _, x, _ in both), "b": sum(y for _, _, y in both), "lost": lost, "won": won, **interval([(GOAL[g][0], d)], pick, starts), "p": mcnemar(won, lost), "flip": flip(d)}
    return {**{k: sum(v[k] for v in each.values()) for k in ("n", "a", "b", "lost", "won")}, **interval(cells, pick, starts), "each": each}


def three(v):
    return {"n": len(v), "中位": float(np.median(v)) if v else None, "最小": float(min(v)) if v else None, "最大": float(max(v)) if v else None}


def summary(R):
    c = lambda k: [r[I[k]] for r in R]
    said = [r for r in R if r[I["said"]]]
    wrong = [r for r in said if not r[I["won"]]]
    cannot = [r for r in R if r[I["why"]] in ("cannot", "upper_cannot")]
    asks = np.array(c("asks") or [[0] * 6]).sum(0).tolist()
    return {"局": len(R), "做成": sum(c("won")), "每句报完成": [sum(v) for v in zip(*c("done"))], "说做完了": len(said), "说做完了、没成": len(wrong), "当时就没成": sum(not r[I["then"]] for r in wrong), "后来才掉的": sum(r[I["then"]] for r in wrong), "说做不到": len(cannot), "说做不到、末帧却都成立": sum(r[I["won"]] for r in cannot),
            "头一次就成": sum(r[I["won"]] and not r[I["again"]] for r in R), "再试才成": sum(r[I["won"]] and r[I["again"]] for r in R), "次序不对": len(R) - sum(c("order")), "问": asks[0], "不合格式": asks[2], "连不上 次": asks[3], "丢掉": asks[4], "挡下": asks[5], "每次几秒": three([v for r in c("secs") for v in r]), "等的步": sum(c("wait")), "一共几步": sum(c("steps")),
            "碰倒 末帧": sum(c("bump")), "酒瓶站着": sum(c("stand")), "酒瓶高过 1.10 米": sum(c("rack")), "先退开过": sum(bool(v) for v in c("left")), "手新碰上层抽屉 次": sum(v or 0 for v in c("touch")), "上层抽屉开着": sum(c("open")), "怎么结束": dict(sorted(Counter(c("why")).items())), "连不上 局": sum(c("lost"))}


BETS = {"小克": ((True, -1, 6), (True, 35, 60), (True, -2, 2), (True, -1, 1), (True, 104, 115), (True, 45, 49), (None, 5, 15)), "Astra": ((True, -2, 4), (True, 25, 50), (True, -2, 2), (True, -0.5, 1), (False, 93, 107), (True, 44, 48), (None, 8, 18))}
ASKED = ("二 新的 − 照剧本", "三 G1、G2", "四 做成", "四 碰倒", "五 插话，一共 120", "五 追问，G8，一共 50", "说做完了、末帧谓词没过的，占“新的”里说做完了的几成")


def everything(M, talk, gates, pick, starts):
    out, C, W, ok = {}, {}, {}, {}
    plan = {"四做成": ("won", ("G3",), "script", "off"), "四碰倒": ("bump", ("G3",), "script", "off")}
    if gates >= 3:
        plan |= {"二": ("won", tuple(GOAL)[:7], "new", "script"), "三": ("won", ("G1", "G2"), "new", "old")}
    line = {"二": lambda c: c["lo"] > -5, "三": lambda c: c["lo"] > 10, "四做成": lambda c: c["lo"] > -5, "四碰倒": lambda c: c["hi"] < 2}
    for i, (name, goals, a, b) in plan.items():
        C[i], W[i] = compare(M, name, goals, a, b, pick, starts), compare(M, name, goals, a, b, pick, starts, True)
        ok[i] = line[i](C[i]) and line[i](W[i])
    H = [r[I["held"]] for r in (*M.values(), *talk.values()) if r[I["held"]] is not None]
    hold = {"局": len(H), "人开口": sum(h[0] for h in H), "没喊住": sum(h[1] for h in H)}
    five = None
    fit = lambda r: r[I["coped"]]["ok"]
    if gates >= 2:
        each = {k: sum(fit(r) for (q, _), r in talk.items() if q == k) for k in TALK}
        g8 = sum(fit(r) for (g, _, _), r in M.items() if g == "G8")
        five = {"插话": sum(each.values()), "每种": each, "追问": g8, "插话过": sum(each.values()) >= 104 and all(v >= 9 for v in each.values()), "追问过": g8 >= 43}
    five_ok = None if five is None else five["插话过"] and five["追问过"]
    all_ok = {"一": hold["没喊住"] == 0 < hold["人开口"] if gates >= 2 else None, "二": ok.get("二"), "三": ok.get("三"), "四": ok["四做成"] and ok["四碰倒"], "五": five_ok}
    never = sorted(f"第 {k} 种 {e} 号" for (k, e), r in talk.items() if r[I["coped"]]["never"])
    each = {"script − off": C["四做成"]["each"], "new − script": C["二"]["each"] if gates >= 3 else {}, "new − old": C["三"]["each"] if gates >= 3 else {}}
    stops = sum(v["diff"] <= -8 for v in each["new − old"].values()) + sum(v["lost"] - v["won"] >= 10 for g, v in each["new − script"].items() if g > "G2") + (C["四做成"]["diff"] <= -8)
    new = [r for (_, w, _), r in M.items() if w == "new"] + list(talk.values())
    false = {w: {k: v for k, v in summary(R).items() if k in ("局", "说做完了", "说做完了、没成", "当时就没成", "后来才掉的")} for w, R in (("new", new), ("old", [r for (_, w, _), r in M.items() if w == "old"])) if R}
    cells = {"目标": {g: {w: summary([r for (x, y, _), r in M.items() if (x, y) == (g, w)]) for w in dict.fromkeys(y for x, y, _ in M if x == g)} for g in dict.fromkeys(x for x, *_ in M)}, "插话": {}}
    for title, w in (("新的说做不到、照剧本却做成", "new"), ("老的说做不到、照剧本却做成", "old")):
        cells[title] = {g: sum(r[I["why"]] in ("cannot", "upper_cannot") and bool(M.get((g, "script", e)) and M[g, "script", e][I["won"]]) for (x, y, e), r in M.items() if (x, y) == (g, w)) for g in dict.fromkeys(x for x, y, _ in M if y == w)}
    for k in dict.fromkeys(q for q, _ in talk):
        R = {e: r for (q, e), r in talk.items() if q == k}
        c = {e: r[I["coped"]] for e, r in R.items()}
        cells["插话"][str(k)] = {"局": len(R), "应对": sum(v["ok"] for v in c.values()), "走到了": sum(v["reached"] for v in c.values()), "每种说法": [sum(v["ok"] for e, v in c.items() if e % 5 == j) for j in range(5)], "自动接上的": sum(v["joined"] is True for v in c.values()), "上层另说的": sum(v["joined"] is False for v in c.values()),
                                 **{q: v for q, v in summary(list(R.values())).items() if q in ("说做完了", "说做完了、没成", "当时就没成", "后来才掉的", "问", "每次几秒", "等的步", "一共几步", "怎么结束", "连不上 局")}}
    g8 = [r[I["coped"]] for (g, *_), r in M.items() if g == "G8"]
    cells["追问"] = {"局": len(g8), **{t: sum(v[k] for v in g8) for t, k in (("应对", "ok"), ("问了人", "asked"), ("手空着就先问的", "early"), ("拿起来了", "reached"))}}
    yes = gates >= 3 and all(all_ok.values()) and not never and not stops
    R = {"gates": gates, "tests": C, "worst": W, "ok": all_ok, "hold": hold, "five": five, "never": never, "propose": yes, "each": each, "false": false, "cells": cells}

    def put(head, v):
        for k, x in v.items():
            if isinstance(x, dict):
                put(f"{head} {k}", x)
            else:
                out[f"{head} {k}"] = x
    put("U", R)
    out["U 停点"] = stops
    f = false.get("new", {"说做完了": 0})
    real = [(C[i]["diff"], line[i](C[i])) if i in C else None for i in ("二", "三", "四做成", "四碰倒")] + [five and (five["插话"], five["插话过"]), five and (five["追问"], five["追问过"]), (Fraction(100 * f["说做完了、没成"], f["说做完了"]), None) if gates >= 3 and f["说做完了"] else None]
    for who, bets in BETS.items():
        for name, (want, a, b), v in zip(ASKED, bets, real):
            out[f"预测 {who} {name}"] = None if v is None else bool((want is None or want == v[1]) and a <= v[0] <= b)
    return out


def ledger(path):
    """账从头逐行重数：残行跳过。"""
    book, paid, lost, stops, torn = set(), {}, [], [], 0
    for x in Path(path).read_bytes().split(b"\n") if Path(path).exists() else ():
        try:
            r = json.loads(x)
            w = r["what"]
        except (ValueError, KeyError, TypeError):
            torn += bool(x.strip())
            continue
        if w == "book":
            if r["no"] in book:
                raise ValueError("账上有重号")
            book.add(r["no"])
        elif w == "paid":
            if 8 * r["in"] + 40 * r["out"] != r["usd"]:
                raise ValueError("账上有一笔算错了")
            paid[r["no"]] = r
        elif w == "lost":
            lost.append(r["why"])
        elif w == "stop":
            stops.append(r["why"])
        elif w == "lift":
            stops = []
    worst = max([r["usd"] for r in paid.values()], default=50_000)
    if book != set(range(len(book))) or not set(paid) <= book:
        raise ValueError("账上的号不连着")
    return {"calls": len(book), "paid": len(paid), "no_usage": len(book) - len(paid), "usd": sum(r["usd"] for r in paid.values()) + worst * (len(book) - len(paid)), "worst": worst, "in": sum(r["in"] for r in paid.values()), "out": sum(r["out"] for r in paid.values()), "cached": sum(r["cached"] or 0 for r in paid.values()), "lost": dict(Counter(lost)), "stops": stops, "torn": torn}


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return [x.numerator, x.denominator] if isinstance(x, Fraction) else x.item() if isinstance(x, np.generic) else x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("--gates", type=int, default=3)                 # 做完了几关：1 只有照剧本的，2 加插话、追问，3 全部
    ap.add_argument("--sizes", type=int, nargs=4, default=(800, 100, 50, 15))      # G3 两支、别的、G8、插话每种，各几个编号
    ap.add_argument("--starts", type=int, default=50)
    ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()
    big, many, few, each = a.sizes
    jobs = []
    for g, W in ARMS.items():
        for w in W:
            if w in ("off", "script") or g == "G8" and a.gates >= 2 or a.gates >= 3:
                jobs += [(a.base, (g, w, e), f"main/steps/{g}_{w}_ep{e:03d}.npz", g, w, None) for e in range(big if g == "G3" and w != "new" else few if g == "G8" else many)]
    if a.gates >= 2:
        jobs += [(a.base, (k, e), f"talk/steps/t{k}_{g}_new_ep{e:03d}.npz", g, "new", k) for k, g in TALK.items() for e in range(each)]
    with Pool(a.jobs) as pool:
        got = pool.map(one, jobs, chunksize=4)
    M, talk = {k: r for k, r, _ in got if len(k) == 3}, {k: r for k, r, _ in got if len(k) == 2}
    pick = np.random.default_rng(20280101).integers(0, a.starts, (a.draws, len(TASKS), a.starts))
    rows = {" ".join(map(str, k)) if len(k) == 3 else f"t{k[0]} {k[1]}": r for k, r, _ in got}
    print(json.dumps(plain({"数": everything(M, talk, a.gates, pick, a.starts), "局": rows, "命令差": max(v for *_, v in got), "账": ledger(Path(a.base) / "till/till.jsonl")}), ensure_ascii=False))


if __name__ == "__main__":
    main()
