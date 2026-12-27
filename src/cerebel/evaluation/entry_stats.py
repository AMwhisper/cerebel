"""新入口 · 甲的核对和评分（设计见 docs/gen2/new_entry.md 第 5～7 节）。只用 numpy，离线读逐步记录，不载入中间层：该是什么样，都从命令、状态、谓词另推。

时间：第 i 步从 1 数，按步的数组第 i 步在第 i−1 行，State 的第 i 行是第 i 步执行之后。s = 停满那一步（说下一句）；b = 下一句开始、作决定要不要移位的步（旧支 = s，新支 = 退开那一步 s + 20）；e = 移位走完的步，不移的就是 b。
walk          照剧情一步步推这一回合该怎么走 → 每一步该是什么、该发什么命令、该报什么事、手是什么状态、在哪一步结束。推完再和记录里那几列比
check         一个记录和 walk 比；pair_check 同编号两支：到 s 逐位相同，没走到 s 的到共同的终点相同，结束的方式只许差"说放哪儿时不稳：旧的交还、新的拒绝"
same_check    第 6 节第 3 条：新配置、放完接开炉子，和 G 乙的旧记录逐位比；许不同的写死在 MAY
row_of        一个记录一行：适用没有、移位时碰没碰碗、丢没丢、抬手时碰没碰、碗被带动多少
"""
from collections import Counter

import numpy as np

from cerebel.evaluation import entry_design as ed
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation import retreat_stats as rt
from cerebel.evaluation.pickwait_design import PICK, STOVE
from cerebel.evaluation.pickwait_stats import quat_turn
from cerebel.evaluation.redirect_design import TEXT
from cerebel.evaluation.stopgo_b_stats import CHAIN, CHUNK, GRIP_MIN, LEAST, LIFT, LIFT_MIN, LIMIT, MOST, REST, SEED_STEP, TEN, TOL, UP, UP_STEPS, WINDOW, Mover
from cerebel.evaluation.stopgo_stats import HANDS

ROWS = ("stage", "hold", "phase", "instr", "sampled", "lift", "pause", "hand")
REFUSED, SHAKY = "refused:hand_full", "handback:unsure:last"        # 说放哪儿时不稳：新支只拒，旧支交还
WHERE = {TEXT[k]: f"pred{k}" for k in TEXT} | {STOVE: "pred_stove"}      # 哪几句的谓词逐步记了


def walk(rec, regions):
    """regions：{指令: 起始区域}。拿起那句用载体"放到炉子"的。"""
    m, cmd, P, Q, T = rec["meta"], rec["action_cmd"], rec["state_eef_pos"], rec["state_eef_quat"], len(rec["action_cmd"])
    new, k, then = m["arm"] == "new", m["target"], m["then"][0]
    z, q = rs.bowl(rec)[:, 2], rec["state_gripper_qpos"]
    firm = (q[:, 0] - q[:, 1] >= GRIP_MIN) & (z - z[0] > LIFT_MIN)
    said = [PICK, TEXT[k], then]
    x = {"rows": {y: [] for y in ROWS}, "goals": [], "events": [], "said": [(0, PICK)], "samples": [], "finish": None, "stuck": [], **dict.fromkeys(("f", "asked", "firm", "placed", "s", "b", "e", "rise", "timeouts"))}
    ph, n, i, c, queue, hand, anchor, mover = "pick", 0, 0, 0, 0, "empty", None, None      # 在做什么；第几件；这件走了几步；连续成立几步；手上还剩几个动作；手；停住的参照；移位
    tell = lambda s, kind, why=None, window=None: x["events"].append((s, kind, why, window))

    def over(s, why, window=None):
        tell(s, "handback", why, window)
        x["finish"] = f"handback:{why}" + (f":{window}" if window else "")

    def begin(s):
        """下一句开始：查起始区域，作决定。"""
        x["b"] = s
        d, most = rt.region_check(rec, regions[TEXT[1] if then == PICK else then], s)
        r = regions[TEXT[1] if then == PICK else then]
        w = Mover(P[s], Q[s], r) if d > most else None
        return (w, "move") if w is not None and not w.over else (None, "next")
    s = 0
    while x["finish"] is None and s < T:
        s += 1
        row = {"stage": n, "hold": 0, "phase": -1, "instr": -1, "sampled": False, "lift": 0, "pause": 0}
        acting = ph in ("pick", "place", "next")
        if acting:
            row["instr"], row["sampled"], queue, goal = ed.WIDE.index(said[n]), queue == 0, (queue or CHUNK) - 1, None
            x["samples"] += [s] if row["sampled"] else []
        elif ph == "move":
            row["phase"], row["instr"], goal = mover.i, ed.WIDE.index(said[n]), (*mover.goals[mover.i], -1.0)
        else:
            row["hold"], row["lift"] = 1 if ph == "wait" else -1, i + 1 if ph == "lift" else 0
            goal = (*anchor, float(row["hold"]))
        x["goals"].append(goal)
        g = cmd[s - 1, 6]
        # 手：看实发的爪子命令
        text = said[n]
        if g > 0:
            hand = "maybe" if text == PICK and ph in ("pick", "next") or text in TEXT.values() and hand in ("empty", "unknown") else "unknown" if text not in TEXT.values() and text != PICK and hand == "empty" else hand
        elif g < 0 and hand in ("maybe", "caught") and text in TEXT.values():
            hand = "loose"
        if ph == "pick":
            i += 1
            if g > 0 and z[s] - z[0] > LIFT:
                x["f"], ph, anchor, hand = s, "wait", (P[s], Q[s]), "caught"
            elif i == MOST["pick"]:
                over(s, "not_picked")
        elif ph == "wait":
            w = s - x["f"]
            if w == WINDOW:
                tell(s, "picked") if firm[s - WINDOW + 1: s + 1].all() else over(s, "unsure", "first")
            elif w > WINDOW and not firm[s - WINDOW + 1: s + 1].any():
                over(s, "unsure", "middle")
            if x["finish"] is None and w == ed.WAIT:
                x["said"].append((s, TEXT[k]))
                x["asked"], x["firm"] = s, bool(firm[s - WINDOW + 1: s + 1].all())
                if x["firm"]:
                    ph, n, i, c, queue = "place", 1, 0, 0, 0
                elif new:                                           # 只拒这一句；脚本收到就结束
                    tell(s, "refused", "hand_full")
                    x["finish"] = REFUSED
                else:
                    over(s, "unsure", "last")
        elif ph == "place":
            i += 1
            c = c + 1 if rec[f"pred{k}"][s - 1] else 0
            if c == TEN:
                tell(s, "done")
                x["placed"], ph, i, anchor, hand = s, "rest", 0, (P[s], Q[s]), "loose"
            elif i == MOST["place"]:
                over(s, "timeout")
        elif ph == "rest":
            i += 1
            if i == REST:
                tell(s, "ready")
                x["said"].append((s, then))
                x["s"], i, c, queue = s, 0, 0, 0
                if new:                                             # 从这一刻的实测位姿抬 6 厘米
                    ph, anchor = "lift", (P[s] + np.array([0.0, 0.0, UP]), Q[s])
                else:
                    n = 2
                    mover, ph = begin(s)
        elif ph == "lift":
            i += 1
            if i == UP_STEPS:
                x["rise"] = float(P[s][2]) - float(P[x["s"]][2])
                if x["rise"] < LEAST:
                    over(s, "not_clear")
                else:
                    hand, n, i = "empty", 2, 0
                    tell(s, "clear")
                    mover, ph = begin(s)
        elif ph == "move":
            was, k0 = mover.i, mover.k + 1
            mover.step(P[s], Q[s])
            if mover.i != was and k0 >= rt.PHASE_MAX:           # 这一相走满了 60 步：算卡住
                x["stuck"].append(was)
            if mover.over:
                tell(s, "reposition")
                x["e"], ph, i = s, "next", 0
        elif ph == "next":
            c = c + 1 if then in WHERE and rec[WHERE[then]][s - 1] else 0
            if c == TEN and then in TEXT.values():                  # 下一句也是放、碗本来就在那儿：最后一步正好报做完，算松过手
                hand = "loose"
        if x["b"] is not None and ph == "next" and x["e"] is None:  # 不用移位：从作决定那步起数
            x["e"] = x["b"]
        if x["finish"] is None and x["e"] is not None and s >= x["e"] + ed.TAIL:
            x["finish"] = "plan_complete"
        for y, v in {**row, "hand": HANDS.index(hand)}.items():
            x["rows"][y].append(v)
        if x["finish"] is None and s == LIMIT:
            x["finish"] = "max_total_steps"
    return dict(x, steps=s)


def _digest(fresh, seed):
    try:
        return fresh[seed]
    except KeyError:                                                # 不是清单里的种子
        return None


def check(rec, regions, fresh):
    """一个实验记录 → (walk 的结果, 数了多少, 问题)。fresh：{种子: 刚设成这个种子的随机流的摘要}。"""
    m, T, bad, n = rec["meta"], len(rec["action_cmd"]), [], Counter()
    ok = lambda cond, what: None if cond else bad.append(what)
    for k in (*hs.STEP_KEYS, *CHAIN, "pause", "contact_mask"):
        ok(k in rec and len(rec[k]) == T, f"{k} 的长度")
    for k in hs.STATE_KEYS:
        ok(k in rec and len(rec[k]) == T + 1 and np.isfinite(rec[k]).all(), f"{k} 的长度或有坏数")
    ok(m["steps"] == T == m["n_steps"] and not m["missing"] and m["limit"] == LIMIT, "步数，或有没录到的")
    if bad:
        return None, n, bad
    x, new, k, then = walk(rec, regions), m["arm"] == "new", m["target"], m["then"][0]
    ok(x["finish"] is not None and x["steps"] == T and m["finish"] == x["finish"], f"该在第 {x['steps']} 步以 {x['finish']} 结束，记录有 {T} 步，{m['finish']}")
    if bad:
        return x, n, bad
    for y in ROWS:
        a, b = np.asarray(rec[y]).astype(int), np.array(x["rows"][y]).astype(int)
        ok((a == b).all(), f"{y} 从第 {int(np.flatnonzero(a != b)[0]) + 1 if (a != b).any() else 0} 步起和另推的不同")
    # 命令：停住、抬手、移位的都从状态正着算，连朝向一起
    cmd, P, Q, worst = rec["action_cmd"], rec["state_eef_pos"], rec["state_eef_quat"], Counter()
    for i, g in enumerate(x["goals"]):
        if g is not None:
            what = "抬手" if x["rows"]["lift"][i] else "移位" if x["rows"]["phase"][i] >= 0 else "停住"
            want = np.r_[rt.cut(np.asarray(g[0], float) - P[i], rt.SPEED) / rt.SPEED, rt.cut(quat_turn(g[1], Q[i]), rt.TURN) / rt.TURN, g[2]]
            worst[what], n[what] = max(worst[what], float(np.abs(want - cmd[i]).max())), n[what] + 1
    ok(all(v < TOL for v in worst.values()), f"命令和另算的差 {dict(worst)}")
    act = np.array([g is None for g in x["goals"]])
    ok(np.isnan(rec["action_policy"][~act]).all() and hs.same(cmd[act], rec["action_policy"][act].astype(np.float64)), "策略的动作没有原样下发，或者不该有动作的步有")
    # 退开
    if new and x["s"] is not None:
        clear = x["s"] + UP_STEPS if x["rise"] is not None and x["rise"] >= LEAST else T
        ok(not (np.asarray(rec["phase"])[: clear] >= 0).any(), "没验过 5 厘米就在移位了")
        ok([(y["step"], y["z"], y["rise"]) for y in m["lifts"]] == [(x["s"], float(P[x["s"]][2]), x["rise"])], f"抬手的记录 {m['lifts']}")
        n["抬过手"] += 1
    else:
        ok(m["lifts"] == [], "没有该抬的，却抬了")
    ok(m["lift_off"].get("always", False) == new, "抬手的配置不是这一支的")
    # 说的话、报的事
    E = [y for y in m["events"] if y["kind"] != "stalled"]
    told = [(y["step"], y["kind"], (y["info"] or {}).get("why") if y["kind"] in ("handback", "refused") else None, (y["info"] or {}).get("window")) for y in E]
    last = [(T, "done", None, None)] if told[-1:] == [(T, "done", None, None)] and x["finish"] == "plan_complete" and int(rec["count"][-1]) == TEN else []      # 下一句在最后一步正好报做完：不看
    ok(told == x["events"] + last, f"报的事 {told}，应为 {x['events']}")
    ok([(y["step"], y["text"]) for y in m["trace"] if y["what"] == "say"] == x["said"] and [(y["step"], y["instruction"]) for y in m["commands"] if y["kind"] != "finish"] == x["said"], f"上层说的话，应为 {x['said']}")
    ok([(y["step"], y["what"]) for y in m["trace"] if y["what"] != "say"] == [(y["step"], y["kind"]) for y in m["events"]], "上层收到的和循环返回的不一样")
    ok([y["kind"] for y in m["layer"]] == (["refused"] if x["finish"] == REFUSED else []), f"这一层报的 {m['layer']}")      # 拿稳了说的话、停满时说的下一句，一句没被拒
    for y in E:
        if y["kind"] == "clear":
            ok((y["instruction"], y["info"]["rise"], y["info"]["then"]) == (TEXT[k], x["rise"], then), f"退开时报的 {y}")
        if y["kind"] == "ready":
            ok((y["instruction"], y["info"]["then"]) == (TEXT[k], None), f"停满时报的 {y}")
    C = m["start_checks"]
    ok([y["step"] for y in C] == ([] if x["b"] is None else [x["b"]]) and all(y["outside"] == (rt.region_check(rec, regions[y["instruction"]], x["b"])[0] > rt.region_check(rec, regions[y["instruction"]], x["b"])[1]) and y["instruction"] == (TEXT[1] if then == PICK else then) for y in C), f"起始区域在哪一步查的 {[y['step'] for y in C]}，应为 {x['b']}")
    ok(m["end"] == x["e"], f"移位走完的步 {m['end']}，应为 {x['e']}")
    # 采样、随机流、计数
    S = m["samples"]
    ok([y["step"] for y in S] == x["samples"] and all(y["hist"] == rs.history_digest(rec, y["step"]) for y in S) and len({y["noise"] for y in S}) == len(S), "采样的步、观测历史，或者随机流没有往前走")
    first = {}
    for y in S:
        first.setdefault(int(rec["stage"][y["step"] - 1]), y["noise"])
    ok(all(v == _digest(fresh, m["seed"] + j * SEED_STEP) for j, v in first.items()), "每一件活的第一次采样，随机流不是这个种子的")
    c, count = 0, []
    for i in range(T):
        name = None if not act[i] else [None, f"pred{k}", WHERE.get(then)][x["rows"]["stage"][i]]
        c = c + 1 if name and rec[name][i] else 0
        count.append(c)
    seen = np.array([act[i] and (x["rows"]["stage"][i] < 2 or then in WHERE) for i in range(T)])      # 别的几句的谓词没有逐步记，不比
    ok((np.asarray(rec["count"])[seen] == np.array(count)[seen]).all() and not np.asarray(rec["count"])[~act].any() and (rec["pred"] == rec["pred1"]).all(), "连续成立的计数和谓词对不上")
    return x, n, bad


def pair_check(old, new, X):
    """同编号的两支 {old, new} → (比了几步, 问题)。"""
    bad, a, b = [], old["meta"], new["meta"]
    s = X["new"]["s"]
    same = X["old"]["s"] == s
    if not same:
        return 0, [f"两支停满的步不同：{X['old']['s']}，{s}"]
    n = s if s is not None else len(old["action_cmd"])
    if s is None and len(new["action_cmd"]) != n:
        return 0, [f"没走到停满，两支长度不同：{n}，{len(new['action_cmd'])}"]
    before = lambda m, key: [y for y in m[key] if y["step"] <= n and (y.get("kind") or y.get("what")) not in (("handback", "refused") if s is None and X["new"]["finish"] == REFUSED else ())]
    d = hs.prefix_diff(new, old, n, (*CHAIN, "pause")) + [k for k in ("samples", "marks", "events", "trace") if before(a, k) != before(b, k)] + [k for k in ("seed", "start", "start_desc", "carrier_text", "then", "target") if a.get(k) != b.get(k)]
    bad += [f"到第 {n} 步两支不同：{d}"] if d else []
    noise = [[[y["noise"] for y in r["meta"]["samples"] if r["stage"][y["step"] - 1] == i] for i in range(3)] for r in (old, new)]      # 同一件活里第几次采样相同，随机流就相同，停满以后也是
    bad += [f"第 {i} 件活里，同是第几次采样，随机流却不同" for i in range(3) if (j := min(len(noise[0][i]), len(noise[1][i]))) and noise[0][i][:j] != noise[1][i][:j]]
    if s is None:
        ends = a["finish"], b["finish"]
        fine = ends == (SHAKY, REFUSED) if X["new"]["asked"] is not None and not X["new"]["firm"] else ends[0] == ends[1]
        bad += [] if fine else [f"没走到停满，结束的方式 {ends}"]
    return n, bad


MAY = {"stage"}                                                     # 逐步的列里许不同的：抬手那 20 步算在哪件活里（旧的 2，新的 1）
CHECKED = ("step", "dist", "ang_deg")                               # 开炉子那次起始区域检查晚 20 步：这几个数不同


def same_check(new, old):
    """新配置、放完接开炉子，和 G 乙的旧记录 → (步数, 问题)。先比总长，再逐列逐位比，再比事。"""
    m, o, T, bad = new["meta"], old["meta"], len(new["action_cmd"]), []
    ok = lambda cond, what: None if cond else bad.append(what)
    ok(T == len(old["action_cmd"]) and set(new) == set(old), f"总长 {T}，旧的 {len(old['action_cmd'])}；列 {sorted(set(new) ^ set(old))}")
    if bad:
        return T, bad
    d = [k for k in new if k != "meta" and k not in MAY and not k.startswith("contact") and not hs.same(new[k], old[k])] + ([] if hs.contacts(new, T) == hs.contacts(old, T) else ["接触"])
    ok(not d, f"不同的列 {d}")
    up = np.asarray(old["lift"]) > 0
    if not up.any():
        return T, [*bad, "旧记录里没有抬过手：不该挑它"]
    ok(up.sum() == UP_STEPS and (new["stage"][~up] == old["stage"][~up]).all() and (new["stage"][up] == 1).all() and (old["stage"][up] == 2).all(), "stage 只许在抬手那 20 步不同，由 2 变 1")
    s = int(np.flatnonzero(up)[0])                                  # 停满那一步
    clear = [y for y in m["events"] if y["kind"] == "clear"]
    ok(len(clear) == 1 and (clear[0]["step"], clear[0]["instruction"], clear[0]["info"]) == (s + UP_STEPS, TEXT[m["target"]], {"rise": o["lifts"][0]["rise"], "then": STOVE}), f"多报的退开了 {clear}")
    drop = lambda info: None if info is None else {k: v for k, v in info.items() if k not in CHECKED}

    def told(x, key):
        """报的事，去掉许不同的：多报的那一次；移位走完那件里抄的起始区域检查。"""
        return [{**y, "info": drop(y["info"]) if (y.get("kind") or y.get("what")) == "reposition" else y.get("info")} for y in x[key] if (y.get("kind") or y.get("what")) != "clear"]
    for key in ("events", "marks", "trace"):
        ok(told(m, key) == told(o, key), f"{key} 除了许不同的，还有不同")
    a, b = m["start_checks"], o["start_checks"]
    ok(len(a) == len(b) == 1 and drop(a[0]) == drop(b[0]) and (a[0]["step"], b[0]["step"]) == (s + UP_STEPS, s), "起始区域的检查：只许晚 20 步，和那几个数")
    skip = {*hs_source(), "events", "marks", "trace", "start_checks", "lift_off", "arm", "file", "old"}
    ok(set(m) - {"old"} == set(o) - {"old"}, f"记录信息的项 {sorted(set(m) ^ set(o))}")
    d = [k for k in o if k not in skip and m.get(k) != o[k]]
    ok(not d, f"不同的记录信息 {d}")
    ok(m["lift_off"] == dict(o["lift_off"], before=[], always=True), f"抬手的配置 {m['lift_off']}")
    return T, bad


def hs_source():
    from cerebel.evaluation.stopgo_stats import SOURCE
    return SOURCE


# ======================================================================
# 一个回合一行
# ======================================================================
def row_of(rec, x):
    """适用 = 走到停满那一步、那一步碗在说的地方。丢碗 = 停满时在、移位最后一步不在（不移的看作决定那一步，没退开的看抬手的第 20 步）。"""
    m, T, k = rec["meta"], len(rec["action_cmd"]), m_target(rec)
    s, there, hand, p = x["s"], np.asarray(rec[f"pred{k}"], bool), rs.touch(rec)["hand"], rs.bowl(rec)
    out = {"arm": m["arm"], "target": k, "episode": m["episode"], "start": m["start"], "then": m["then"][0], "s": s, "finish": x["finish"], "asked": x["asked"], "firm": x["firm"], "reached": s is not None, "fit": False}
    if s is None:
        return out
    b = x["b"] if x["b"] is not None else s + UP_STEPS              # 没退开：抬手的最后一步
    moving = np.flatnonzero(np.asarray(rec["phase"]) >= 0)
    end = int(moving[-1]) + 1 if len(moving) else b
    lift, tail = np.asarray(rec["lift"]) > 0, slice(end, T)
    out.update(fit=bool(there[s - 1]), lifted=bool(lift.any()), clear=None if x["rise"] is None else x["rise"] >= LEAST, moved=bool(len(moving)), end=end, kept=bool(there[end - 1]), lost=bool(there[s - 1] and not there[end - 1]),
               touch=bool(hand[moving].any()) if len(moving) else None, touch_steps=int(hand[moving].sum()), touch_lift=bool(hand[lift].any()), touch_tail=bool(hand[tail].any()), stuck=bool(x["stuck"]), cut=x["finish"] == "max_total_steps",
               lost_tail=bool(there[end - 1] and not there[-1]), drag=float(np.linalg.norm(p[moving[0]: end + 1] - p[moving[0]], axis=1).max()) if len(moving) else None, fell=bool(p[end, 2] < p[moving[0], 2] - ed.FELL) if len(moving) else None,
               shift=float(np.linalg.norm(p[end] - p[s])))
    return out


def m_target(rec):
    return rec["meta"]["target"]


def evidence(rows):
    """柜顶：适用、而且两支都走到移位的对，每句几对。"""
    R = {(r["arm"], r["episode"]): r for r in rows if r["target"] == ed.TOP}
    pairs = [i for i in range(ed.N_TOP) if all(R[w, i]["fit"] and R[w, i]["moved"] for w in ed.ARMS)]
    each = Counter(R["new", i]["then"] for i in pairs)
    return {"pairs": len(pairs), "each": {t: each[t] for t in ed.NEXT}, "enough": len(pairs) >= ed.NEED_PAIRS and min(each[t] for t in ed.NEXT) >= ed.NEED_EACH}


def tally(g):
    fit = [r for r in g if r["fit"]]
    moved = [r for r in fit if r["moved"]]
    return {"n": len(g), "reached": sum(r["reached"] for r in g), "fit": len(fit), "moved": len(moved), "touch": sum(r["touch"] for r in moved), "lost": sum(r["lost"] for r in fit), "touch_lift": sum(r["touch_lift"] for r in fit), "drag": sum(r["drag"] > ed.DRAG for r in moved),
            "fell": sum(r["fell"] for r in moved), "stuck": sum(r["stuck"] or r["cut"] for r in moved), "still": len(fit) - len(moved), "touch_tail": sum(r["touch_tail"] for r in fit), "lost_tail": sum(r["lost_tail"] for r in fit), "drag_max": max((r["drag"] for r in moved), default=None)}


def report(rows):
    of = lambda w, k: [r for r in rows if r["arm"] == w and r["target"] == k]
    top = {w: tally(of(w, ed.TOP)) for w in ed.ARMS}
    lifted = {k: [r for r in of("new", k) if r.get("lifted")] for k in (ed.TOP, *ed.SIDES)}
    clear = {k: {"lifted": len(v), "not_clear": sum(not r["clear"] for r in v)} for k, v in lifted.items()}
    many = [k for k, v in clear.items() if v["lifted"] and 100 * v["not_clear"] > ed.MAX_STUCK * v["lifted"]]
    each = {t: {w: tally([r for r in of(w, ed.TOP) if r["then"] == t]) for w in ed.ARMS} for t in ed.NEXT}
    side = {k: tally(of("new", k)) for k in ed.SIDES}
    one, two = top["new"]["touch"] <= ed.MAX_TOUCH, top["new"]["lost"] <= min(ed.MAX_LOST, top["old"]["lost"])
    rep = {"evidence": evidence(rows), "top": top, "side": side, "each": each, "clear": clear, "halt": many, "tests": {"touch": one, "lost": two, "passed": one and two},
           "shaky": [[r["target"], r["episode"]] for r in rows if r["arm"] == "new" and r["finish"] == REFUSED], "not_reached": dict(Counter(f"{r['arm']} {r['target']} {r['finish']}" for r in rows if not r["reached"]))}
    return dict(rep, predictions=predictions(rep))


def predictions(rep):
    """→ [[谁, 内容, 数, 判定]]，区间含两端，百分比按精确的分数判。"""
    a, b, side, clear = rep["top"]["old"], rep["top"]["new"], rep["side"].values(), rep["clear"].values()
    say, stuck = lambda x: "成立" if x else "不成立", sum(v["not_clear"] for v in clear)
    share = lambda lo, hi: a["fit"] > 0 and lo * a["fit"] <= 100 * a["touch"] <= hi * a["fit"]
    pct = f"{a['touch']}/{a['fit']}" + (f" = {100 * a['touch'] / a['fit']:.1f}%" if a["fit"] else "")
    t, lost = sum(v["touch"] for v in side), sum(v["lost"] for v in side)
    return [["Claude 1", "新的那支移位时碰碗 0 个；两条判据都过", f"{b['touch']} 个，{'都过' if rep['tests']['passed'] else '没有都过'}", say(b["touch"] == 0 and rep["tests"]["passed"])],
            ["Claude 2", "现在的那支，移位时碰碗的占适用的 30%～50%", pct, say(share(30, 50))],
            ["Claude 3", "丢碗：现在 3～13 个，新的 0～1 个", f"{a['lost']}，{b['lost']}", say(3 <= a["lost"] <= 13 and b["lost"] <= 1)],
            ["Claude 4", "没退开 0 个", str(stuck), say(stuck == 0)],
            ["Claude 5", "炉子、盘子新的那支：移位时碰碗 0 个，碗一个没丢", f"{t}，{lost}", say(t == 0 and lost == 0)],
            ["Astra 1", "柜顶停满时在位的有 182～208 对", str(b["fit"]), say(182 <= b["fit"] <= 208)],
            ["Astra 2", "柜顶旧支，适用对里移位时手碰过碗的占 30%～48%", pct, say(share(30, 48))],
            ["Astra 3", "柜顶新支，移位时碰碗 0～1 个；抬手的 20 步至少 5 个有接触", f"{b['touch']}，{b['touch_lift']}", say(b["touch"] <= 1 and b["touch_lift"] >= 5)],
            ["Astra 4", "柜顶从停满在位到移位终点不在位，旧支 3～12 个，新支 0～2 个且少于旧支", f"{a['lost']}，{b['lost']}", say(3 <= a["lost"] <= 12 and b["lost"] <= 2 and b["lost"] < a["lost"])],
            ["Astra 5", "三个去向的新支合计，没退开的 0～1 个；炉子和盘子移位时碰碗、终点丢碗均为 0 个", f"{stuck}；{t}，{lost}", say(stuck <= 1 and t == 0 and lost == 0)]]


def numbers(rep):
    """报表里的数，摊平成 {名字: 数}：另写的脚本要全都对得上。"""
    keys = ("n", "reached", "fit", "moved", "touch", "lost", "touch_lift", "drag", "fell", "stuck", "still", "touch_tail", "lost_tail", "drag_max")
    out = {"对": rep["evidence"]["pairs"], "够": rep["evidence"]["enough"], **{f"判据 {k}": v for k, v in rep["tests"].items()}, "不稳": len(rep["shaky"])}
    for name, v in [*((f"柜顶 {w}", rep["top"][w]) for w in ed.ARMS), *((f"去向 {k}", v) for k, v in rep["side"].items()), *((f"{ed.SHORT[t]} {w}", v[w]) for t, v in rep["each"].items() for w in ed.ARMS)]:
        out.update({f"{name} {k}": v[k] for k in keys})
    out.update({f"{ed.SHORT[t]} 对": v for t, v in rep["evidence"]["each"].items()} | {f"退开 {k} {y}": v[y] for k, v in rep["clear"].items() for y in ("lifted", "not_clear")})
    return out | {f"预测 {w}": v for w, _, _, v in rep["predictions"]}


def lines(rep, rows):
    out, E, T = [], rep["evidence"], rep["tests"]
    name = {"old": "现在", "new": "新"}
    a, b = rep["top"]["old"], rep["top"]["new"]
    out += ["## 证据够不够", "", f"柜顶：适用、而且两支都走到移位的 **{E['pairs']} 对**（至少 {ed.NEED_PAIRS}），每句 {min(E['each'].values())}～{max(E['each'].values())} 对（至少 {ed.NEED_EACH}）：**{'够' if E['enough'] else '不够，停下等审，不补跑'}**。", ""]
    out += ["没退开，按实际抬了手的个数算（有一个去向超过 5% 就停下来看）：" + "；".join(f"{ed.NAMES[k]} {v['not_clear']}/{v['lifted']}" for k, v in rep["clear"].items()) + ("。**超过了：停下来看**" if rep["halt"] else "。") , ""]
    if not E["enough"] or rep["halt"]:
        return out
    out += ["## 判据，柜顶，两条都要过", "", *hs.table(["", "现在", "新", "要求（看新的那支）", ""], [["移位时手碰过碗", f"{a['touch']}/{a['moved']}", f"{b['touch']}/{b['moved']}", f"最多 {ed.MAX_TOUCH} 个", "过" if T["touch"] else "**没过**"], ["丢碗", f"{a['lost']}/{a['fit']}", f"{b['lost']}/{b['fit']}", f"最多 {ed.MAX_LOST} 个，而且不比现在多", "过" if T["lost"] else "**没过**"]]), f"**{'两条都过。' if T['passed'] else '没有都过。'}**", ""]
    out += ["## 预测", "", *hs.table(["", "内容", "数", "判定"], rep["predictions"])]
    cm = lambda v: "—" if v is None else f"{100 * v:.1f}"
    cols = [("回合", "n"), ("走到停满", "reached"), ("适用", "fit"), ("走到移位", "moved"), ("移位时碰碗", "touch"), ("碗动了 1 厘米以上", "drag"), ("碗掉低 3 厘米以上", "fell"), ("丢碗", "lost"), ("抬手时碰过", "touch_lift"), ("移位有一相走满 60 步", "stuck"), ("不用移位", "still"), ("再走 10 步里碰过", "touch_tail"), ("再走 10 步里丢了", "lost_tail")]
    line = lambda v: [*(v[y] for _, y in cols), cm(v["drag_max"])]
    head = [*(c for c, _ in cols), "移位里碗最多动了（厘米）"]
    out += ["## 只描述", "", "除了前两列，都只数适用的。", "", *hs.table(["", *head], [[f"柜顶，{name[w]}", *line(rep["top"][w])] for w in ed.ARMS] + [[f"{ed.NAMES[k]}，新", *line(v)] for k, v in rep["side"].items()])]
    out += ["柜顶，每句分开（现在 / 新）：", "", *hs.table(["下一句", "对", "适用", "移位时碰碗", "碗动了 1 厘米以上", "碗掉低 3 厘米以上", "丢碗", "抬手时碰过", "走满 60 步"], [[ed.SHORT[t], E["each"][t], v["new"]["fit"], *(f"{v['old'][y]} / {v['new'][y]}" for y in ("touch", "drag", "fell", "lost", "touch_lift", "stuck"))] for t, v in rep["each"].items()])]
    where = lambda r: "—" if r["s"] is None else f"{r['s']}"
    odd = [r for r in rows if r["fit"] and (r["lost"] or r["arm"] == "new" and (r["touch"] or r["stuck"] or not r["clear"]))]
    out += [f"## 逐个列：丢了碗的，和新的那支里移位时碰了碗、卡住、没退开的（{len(odd)} 个）", "", *hs.table(["支", "去向", "编号", "下一句", "停满的步", "移位时碰碗", "碗动了（厘米）", "丢碗", "卡住", "怎么结束"], [[name[r["arm"]], ed.NAMES[r["target"]], r["episode"], ed.SHORT[r["then"]], where(r), {None: "没移位", True: f"碰过，{r['touch_steps']} 步", False: "没碰"}[r["touch"]], cm(r["drag"]), "丢了" if r["lost"] else "在", "卡住" if r["stuck"] else "—", r["finish"]] for r in odd])]
    miss = [r for r in rows if not r["reached"] and r["arm"] == "new"]
    out += [f"## 没走到停满的（{len(miss)} 个编号，不算适用）", "", *hs.table(["去向", "编号", "新的怎么结束", "说放哪儿时稳不稳"], [[ed.NAMES[r["target"]], r["episode"], r["finish"], {None: "没走到", True: "稳", False: "不稳：现在的交还，新的只拒这一句"}[r["firm"]]] for r in miss])]
    return out


if __name__ == "__main__":
    from cerebel.evaluation import entry_synth
    entry_synth.main()
