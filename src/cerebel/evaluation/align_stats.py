"""对准（J）的核对、数法、判据、预测、报表（设计见 docs/gen2/align.md 第 5～8 节和登记）。只用 numpy，离线读逐步记录，不载入中间层。喂给模型的五样要用 torch 拼，在 align_replay.py。

时间：环境步从 1 数，按步的数组第 s 步在第 s−1 行，State 的第 s 行是第 s 步执行之后，第 0 行是起始。任务步 = 没停的步，停的步沿用停以前的数。
walk        照设计从头推一遍：哪几步该停着、每次挪手的账、每次采样该减多少。只看状态、实发的命令、做法和老地方，不看记录里停没停那几列
one_check   一个记录自己前后对得上；group_check 同一个编号的几支互相比，遇到不过的接着核完，数清楚各核了多少
start_check 起点那几条。only_one 是登记时的 j，narrow 是 j 的补充（2026-12-28）：能不能往下走看补充的，原来的单列
facts       一支一份：拿起来、合爪、张爪、碰到目的地各在第几步，做没做成，没做成的是哪样……
pair_of     挪了的和原位的一对 → 共同步的 G、放手的 G、落点的 G、合爪的 G；算不了的写明为什么，不记成 0
"""
from collections import Counter
from fractions import Fraction

import numpy as np

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pause_stats as pt
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation import retreat_stats as rt
from cerebel.evaluation.align_design import ALIGN, GOAL, HERE, NOW, STOP, THING, arm
from cerebel.evaluation.follow import mcnemar_exact
from cerebel.evaluation.pause_design import BOTTLE, BOWL, CHEESE, PLATE, SHORT
from cerebel.evaluation.pickwait_stats import quat_turn

FED = ("objects", "sites", "fixture", "proprio", "instruction")
FULL = ("fed_hand", "fed_things", "fed_sites")
SHORTER = {BOWL: "碗", CHEESE: "奶酪", BOTTLE: "酒瓶", PLATE: "盘子"}
ROBOT = ("gripper0", "robot0")                                      # 机器人这边：连手臂一起算
KINDS = ("没拿起来", "中途掉了", "放偏了", "别的")
NO_LIFT, NO_OPEN, EARLY, NO_CLOSE, SHORT_OF = "有一局没提起来", "有一局没张过爪", "共同步早于提起来", "有一局没合过爪", "没走到那一步"
SECTORS = 8
# j 的补充（2026-12-28，看成绩以前写的，docs/gen2/align.md）
SLIP, LEANS, EPS, WIDTH = (21, 71, 121, 171), (6, 21), 1e-12, 79      # #9 挪盘子：哪几个编号许差末位；碗靠着盘子的起点；每个分量的绝对差要小于多少；仿真状态几个数
BODIES = (BOWL, CHEESE, BOTTLE, PLATE)                              # 仿真状态里四样东西的次序
COLS = {(None, "时间"): (0, 1), (None, "手臂关节"): (1, 8), (None, "手指"): (8, 10), (None, "设施关节"): (38, 42), (None, "手臂手指速度"): (42, 51), (None, "设施速度"): (75, 79),      # 仿真状态的列；朝向是 wxyz
        **{(o, x): (a, b) for i, o in enumerate(BODIES) for x, a, b in (("位置", 10 + 7 * i, 13 + 7 * i), ("朝向", 13 + 7 * i, 17 + 7 * i), ("速度", 51 + 6 * i, 57 + 6 * i))}}
FIVE = {(CHEESE, "朝向"): "奶酪朝向", (BOTTLE, "朝向"): "酒瓶朝向", (None, "手臂手指速度"): "手臂手指速度", (CHEESE, "速度"): "奶酪速度", (BOTTLE, "速度"): "酒瓶速度"}      # 朝向：记录里的、仿真状态里的都算
STEP_NAMES = {"逐局": ("拿起来", "第一次张爪", "第二次挪", "手里的第一次碰到目的地", "机器人第一次碰到目的地"), "逐对": ("共同步，或者用不了的原因", "谁先", "哪件先")}


# ======================================================================
# 照设计推一遍
# ======================================================================
def spot(rec, which):
    """要抓的、目的地每一行的水平位置 [T+1, 2]。"""
    m, j = rec["meta"], ad.JOBS[rec["meta"]["instr"]]
    if which == GOAL and j.sites:
        return rec["state_site_pos"][:, m["state_sites"].index(j.goal), :2]
    return rec["state_obj_pos"][:, m["state_objects"].index(j.thing if which == THING else j.goal), :2]


def rise(rec):
    """要抓的比起始高多少 [T+1]。"""
    z = rec["state_obj_pos"][:, rec["meta"]["state_objects"].index(ad.JOBS[rec["meta"]["instr"]].thing), 2]
    return z - z[0]


def walk(rec):
    """→ {held：每步该是停的第几步；stops：每次挪手的账；books：[(从第几行起, 该减的手, 该减的目的地)]}。"""
    m, cmd, P, q, T = rec["meta"], rec["action_cmd"], rec["state_eef_pos"], rec["state_gripper_qpos"], len(rec["action_cmd"])
    way, up, wide = m["way"], rise(rec), q[:, 0] - q[:, 1]
    at, old = {w: spot(rec, w) for w in (THING, GOAL)}, dict(zip((THING, GOAL), map(np.array, ad.JOBS[m["instr"]].old)))
    held, stops, shift, off = np.zeros(T, int), [], np.zeros(2), at[GOAL][0] - old[GOAL]
    books, left = [(0, shift, off)], [] if way == NOW else [THING, GOAL]

    def halt(s, lift):
        nonlocal shift, off
        which, near, n = left.pop(0), False, 0
        if which == GOAL:
            off = at[GOAL][s] - old[GOAL]
        want = at[which][s if which == GOAL else 0] - old[which] - shift if way == ALIGN else np.zeros(2)
        to = P[s, :2] + want
        while s + n < T and n < ad.MOST and not (n >= ad.LEAST and near):
            n += 1
            held[s + n - 1] = n
            near = bool(np.hypot(*(P[s + n, :2] - to)) < ad.NEAR and np.linalg.norm(P[s + n] - P[s + n - 1]) < ad.SLOW)
        got = P[s + n, :2] - P[s, :2]
        shift = shift + got if way == ALIGN else shift
        stops.append({"which": which, "step": s, "lift": lift, "want": want, "to": np.r_[to, P[s, 2]], "held": n, "got": got, "near": near})
        books.append((s + n, shift, off))
        return s + n
    s, n, lift, high = halt(0, None) if left else 0, 0, None, False
    while s < T:
        s, n = s + 1, n + 1
        if left != [GOAL]:
            continue
        shut = cmd[s - 1, 6] > 0
        if lift is None and shut and up[s] > ad.LIFT:
            lift, high = s, False
        elif lift is not None and up[s] <= ad.LIFT_MIN:
            lift = None
        if lift is None:
            continue
        high = high or up[s] >= ad.HIGH or s - lift >= ad.WAIT
        if high and n % ad.CHUNK == 0 and s < T:
            if shut and up[s] > ad.LIFT_MIN and wide[s] >= ad.GRIP_MIN:
                s = halt(s, lift)
            else:
                lift = None
    return {"held": held, "stops": stops, "books": books}


# ======================================================================
# 核对
# ======================================================================
def one_check(rec, fresh=None, n=None):
    """一个记录自己前后对得上 → 问题。n：核完了几局、几次挪手，记进去。"""
    n = Counter() if n is None else n
    m, bad, T = rec["meta"], [], len(rec["action_cmd"])
    ok = lambda cond, what: None if cond else bad.append(what)
    for k in (*hs.STEP_KEYS, *pt.EXTRA, "contact_mask", *rt.ARM_KEYS):
        ok(k in rec and len(rec[k]) == T, f"{k} 的长度")
    for k in hs.STATE_KEYS:
        ok(k in rec and len(rec[k]) == T + 1 and np.isfinite(rec[k]).all(), f"{k} 的长度或有坏数")
    ok(m["steps"] == T == m["n_steps"] and not m["missing"], "步数，或有没录到的")
    ok(all(np.isfinite(rec[k]).all() for k in ("gripper_action_start", "fixture_pos", "fixture_quat")), "爪子的内部目标、设施的长度或有坏数")
    if bad:
        return bad
    # 停在哪几步、每次挪手的账
    x = walk(rec)
    ok((rec["held"] == x["held"]).all(), "停的步和照设计推的不同")
    ok(len(x["stops"]) == len(m["moves"]), f"挪了 {len(m['moves'])} 次，照设计推是 {len(x['stops'])} 次")
    if bad:
        return bad
    P, act = rec["state_eef_pos"], x["held"] == 0
    for a, b in zip(m["moves"], x["stops"]):
        s, d = b["step"], b["held"]
        ok((a["which"], a["step"], a["lift"], a["held"], a["near"]) == (b["which"], s, b["lift"], d, b["near"]), "挪手记的对着哪样、在第几步、停几步、到没到位，和照设计推的不同")
        ok(a["queue"] == 0, "停的那一刻队列不是空的")
        ok(a["before"] == P[s].tolist() and a["after"] == P[s + d].tolist() and a["got"] == b["got"].tolist() and np.abs(np.subtract(a["want"], b["want"])).max() < 1e-12, "停前、停后的位置，或者想挪、实际挪了多少，和记录对不上")
        want = [np.r_[rt.cut(b["to"] - P[i], pt.SPEED) / pt.SPEED, rt.cut(quat_turn(rec["state_eef_quat"][s], rec["state_eef_quat"][i]), pt.TURN) / pt.TURN, 0.0] for i in range(s, s + d)]
        ok(np.abs(np.array(want) - rec["action_cmd"][s:s + d]).max() < pt.TOL, "停住的命令和另算的不同")
        g0 = rec["gripper_action_start"] if s == 0 else rec["gripper_action"][s - 1]
        ok((rec["action_cmd"][s:s + d, 6] == 0).all() and (rec["gripper_action"][s:s + d] == g0).all(), "挪手的时候爪子的命令不是 0，或者内部目标变了")
        n["挪手"] += 1
    told = [(b["step"] + d, w) for b in x["stops"] for d, w in ((0, "paused"), (b["held"], "unpaused"))]
    ok([(y["step"], y["kind"]) for y in m["layer"]] == told and [(y["step"], y["kind"]) for y in m["events"] if y["kind"] != "stalled"] == [*told, (T, m["finish"])], "报的事")
    # 任务步、谓词、计数、首次成立、收尾
    task, own, c, count = np.cumsum(act), rec["own"], 0, []
    ok((rec["task"] == task).all() and m["task_steps"] == int(task[-1]), "任务步数")
    ok(((own == -1) == ~act).all() and not rec["pred"][~act].any(), "停着的时候读了谓词")
    for i in range(T):
        if act[i]:
            c = (0 if i and not act[i - 1] else c) + 1 if own[i] == 1 else 0      # 继续以后从 0 数
        count.append(c)
    count = np.array(count)
    ok((rec["count"] == count).all(), "连续成立的计数")
    hit = np.flatnonzero(own == 1)
    first = int(task[hit[0]]) if len(hit) else None
    ok(m["first"] == first and m["success"] == (first is not None), "首次成立的步")
    stop = np.flatnonzero(((count >= ad.TEN) | (task >= ad.MAX_TASK)) & act)
    ok(len(stop) and stop[0] == T - 1, "收尾的步")
    ok(m["finish"] == ("done" if count[-1] >= ad.TEN else "timeout") and m["ten"] == (count[-1] >= ad.TEN), "收尾的原因")
    ok(m["goal_true_at_start"] is False and m["unavailable"] == [] and (m["instr"] in m["achieved"]) == m["success"], "起点已成立、有查不了的谓词，或首次成立时查的 11 条与自己的对不上")
    # 采样：每 8 个任务步一次，停着的时候一次都没有
    when = np.flatnonzero(act & ((task - 1) % ad.CHUNK == 0))
    want = [[int(i) + 1, int(task[i])] for i in when]
    ok(np.flatnonzero(rec["sampled"]).tolist() == when.tolist() and [[y["step"], y["task"]] for y in m["samples"]] == want, "采样的步")
    ok([y["step"] for y in m["feeds"]] == [s for s, _ in want] and all(len(rec[k]) == len(want) for k in FULL), "策略被叫的步和采样的步对不上")
    ok(all(y["hist"] == rs.history_digest(rec, y["step"]) for y in (*m["samples"], *m["feeds"])), "真的历史被改过")      # 拼五样以前、以后各记一次
    noise = [y["noise"] for y in m["samples"]]
    ok(len(set(noise)) == len(noise) and (m["n_obs_steps"], m["n_action_steps"]) == (2, ad.CHUNK) and (fresh is None or noise[0] == fresh[m["seed"]]), "随机流不是这个种子的，或者没有往前走")
    ok(np.isnan(rec["action_policy"][~act]).all() and hs.same(rec["action_cmd"][act], rec["action_policy"][act].astype(np.float64)), "策略的动作没有原样下发")
    n["局"] += 1
    return bad


def placed_check(rec, table):
    """摆场景：方向照重新生成的随机表，取的是第一个过的；落稳以后实测和抽的差不多。"""
    m, bad = rec["meta"], []
    k, e, p, what = m["instr"], m["episode"], m["placed"], ad.moved(m["instr"], m["layout"])
    ok = lambda cond, what: None if cond else bad.append(what)
    ok(p["moved"] == what and set(p["beside"]) == set(ad.loose(k)), "挪的不是该挪的那样")
    if what is None:
        ok(p["tries"] == [] and p["offset"] == [0.0, 0.0], "原位却挪了")
        return bad
    th = table[k, e, int(m["layout"] == GOAL)]
    n = len(p["tries"])
    ok([t["angle"] for t in p["tries"]] == th[:n].tolist() and all(t["why"] for t in p["tries"][:-1]) and p["tries"][-1]["why"] is None, "没有照次序取第一个过的")
    ok(np.abs(np.array(p["offset"]) - ad.SHIFT * np.array([np.cos(th[n - 1]), np.sin(th[n - 1])])).max() < 1e-12, "挪的向量不是抽的那个")
    i = m["state_objects"].index(what)
    d = rec["state_obj_pos"][0, i] - np.array(p["before"])[i]
    ok(np.abs(d[:2] - p["offset"]).max() < 0.001 and abs(d[2]) < ad.Z_TOL and p["beside"][what] == [], "落稳以后没有在该在的地方，或者还挨着别的")
    return bad


def lost_check(told, table, k, layout, e):
    """挪不成的编号：10 个方向都试过，都有原因。"""
    th = table[k, e, int(layout == GOAL)]
    return [] if [t["angle"] for t in told["tries"]] == th.tolist() and all(t["why"] for t in told["tries"]) and told["moved"] == ad.moved(k, layout) else [f"挪不成的 {layout}，试过的方向对不上"]


def beginning(rec):
    """起始时的一切：状态、扁平状态、夹爪内部目标、设施。"""
    return {**{k: rec[k][0] for k in hs.STATE_KEYS}, "gripper_action_start": rec["gripper_action_start"], "fixture_pos": rec["fixture_pos"], "fixture_quat": rec["fixture_quat"]}


def same_start(a, b):
    x, y = beginning(a), beginning(b)
    return [k for k in x if not hs.same(x[k], y[k])]


def only_one(new, here):
    """原来的 j：挪了的和原位的，起点只差那一样 → (问题, 照登记 j 放过的 [(东西, 毫米, 度)])。照样全跑，单列，不管能不能往下走。"""
    x, y, m = beginning(new), beginning(here), here["meta"]
    what, bad, let = new["meta"]["placed"]["moved"], [], []
    bad += [k for k in ("state_site_pos", "state_fixture_qpos", "state_eef_pos", "state_eef_quat", "state_gripper_qpos", "gripper_action_start", "fixture_pos", "fixture_quat") if not hs.same(x[k], y[k])]
    near = {b.removesuffix("_main") for b in m["placed"]["beside"][what]}
    for i, o in enumerate(m["state_objects"]):
        if o == what or hs.same(x["state_obj_pos"][i], y["state_obj_pos"][i]) and hs.same(x["state_obj_quat"][i], y["state_obj_quat"][i]):
            continue
        mm, deg = 1000 * float(np.linalg.norm(x["state_obj_pos"][i] - y["state_obj_pos"][i])), float(np.degrees(np.linalg.norm(quat_turn(x["state_obj_quat"][i], y["state_obj_quat"][i]))))
        (let if o in near and mm < ad.LEAN_MM and deg < ad.LEAN_DEG else bad).append((o, mm, deg))
    return bad, let


def pieces(rec):
    """起始时的每一样，分开放 → {(哪里的, 哪样东西的, 什么): 数}。仿真状态 79 个数，加上记录里的手、手指、标记点、设施、四样东西、爪子的内部目标。"""
    out = {("仿真状态", o, x): rec["flat"][0, a:b] for (o, x), (a, b) in COLS.items()}
    out |= {("记录", None, k): rec[f"state_{k}"][0] for k in ("site_pos", "fixture_qpos", "eef_pos", "eef_quat", "gripper_qpos")} | {("记录", None, k): rec[k] for k in ("gripper_action_start", "fixture_pos", "fixture_quat")}
    for i, o in enumerate(rec["meta"]["state_objects"]):
        out |= {("记录", o, "位置"): rec["state_obj_pos"][0, i], ("记录", o, "朝向"): rec["state_obj_quat"][0, i]}
    return out


def narrow(new, here, k, e):
    """j 的补充：挪了的和同一编号的原位·现在 → (问题 [(哪一条, 说明)], 放过的差多少)。
    许差的只有：#9 挪盘子的 SLIP 几个编号，FIVE 五样，每个分量的绝对差 < EPS；#9 挪盘子、起点 LEANS、原位时碗真的挨着盘子的，碗的位姿照 j 原来的限度，速度只列出来。
    别的一律 dtype、形状、字节都相同；有非有限数就是没过。被挪的那样自己只查有没有坏数，在不在该在的地方归 placed_check。"""
    odd, what, x, y, bad = (k, new["meta"]["layout"]) == (9, GOAL), ad.moved(k, new["meta"]["layout"]), pieces(new), pieces(here), []
    lean = odd and e % ad.STARTS in LEANS
    by = lean and f"{BOWL}_main" in here["meta"]["placed"]["beside"][PLATE]
    no = lambda rule, text: bad.append((f"补充，{rule}", text))
    note = {"碗": {"记录": [0.0, 0.0], "仿真状态": [0.0, 0.0], "速度": [0.0] * 6}, "五样": dict.fromkeys(FIVE.values(), 0.0)}
    if lean and not by:
        no("碗没挨着", "原位起始时碗没有挨着盘子，不许差")
    if any(r["flat"].dtype != np.float64 or r["flat"].shape[1:] != (WIDTH,) for r in (new, here)) or new["fixture_names"].tolist() != here["fixture_names"].tolist() or x.keys() != y.keys():
        no("类型或坏数", f"仿真状态不是 {WIDTH} 个 float64，或者设施、东西的名字不同")
    for key in [z for z in x if z in y]:
        (where, o, item), a, b = key, np.asarray(x[key]), np.asarray(y[key])
        text = f"{where}里{SHORTER.get(o, '')}的{item}"
        if a.dtype != b.dtype or a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
            no("类型或坏数", f"{text}：dtype、形状不同，或者有非有限数")
        elif o is not None and o == what or a.tobytes() == b.tobytes():
            continue
        elif by and o == BOWL:
            if item == "速度":
                note["碗"]["速度"] = (a - b).tolist()
                continue
            i, order = ("位置", "朝向").index(item), [1, 2, 3, 0] if where == "仿真状态" else [0, 1, 2, 3]
            gap = 1000 * float(np.linalg.norm(a - b)) if i == 0 else float(np.degrees(np.linalg.norm(quat_turn(a[order], b[order]))))
            note["碗"][where][i] = gap
            if not gap < (ad.LEAN_MM, ad.LEAN_DEG)[i]:
                no("碗的限度", f"{text}差 {gap:.4g} {('毫米', '度')[i]}")
        elif odd and e in SLIP and (o, item) in FIVE:
            gap, name = float(np.abs(a - b).max()), FIVE[o, item]
            note["五样"][name] = max(note["五样"][name], gap)
            if not gap < EPS:
                no("五样", f"{text}差 {gap:.3g}")
        else:
            no("一字不差", f"{text}差 {float(np.abs(a - b).max()):.3g}")
    return bad, note


def start_check(R, lost, k, e):
    """起点：原位几支、同布局的两种做法逐字节相同；挪了的和原位·现在，原来的 j、j 的补充各核一遍。
    → {n: 各核了几对, bad: 没过的, old: 原来的 j 没过的 [(k, e, 支, 问题)], notes: 放过的 [(k, e, 支, 差多少, 碗的 13 个数)]}"""
    out, here = {"n": Counter(), "bad": [], "old": [], "notes": []}, R.get(arm(HERE, NOW))
    n, say = out["n"], lambda rule, what, d: out["bad"].append(f"起点［{rule}］{what}：{d}") if d else None
    for w in (arm(HERE, STOP), arm(HERE, ALIGN)):
        if w in R and here is not None:
            say("原位几支", f"{w} 对 {arm(HERE, NOW)}", same_start(R[w], here))
            n["起点 原位"] += 1
    for a in (THING, GOAL):
        u, v = arm(a, NOW), arm(a, ALIGN)
        if u in R and v in R:
            say("同布局", f"{u} 对 {v}", same_start(R[u], R[v]) + ([] if R[u]["meta"]["placed"] == R[v]["meta"]["placed"] else ["挪的不是同一个向量"]))
            n["起点 同布局"] += 1
        elif u in lost or v in lost:
            say("挪不成的", a, [] if lost.get(v, lost.get(u)) == lost.get(u, lost.get(v)) and not {u, v} & set(R) else ["两种做法不一样"])
        for w in (u, v):
            if w in R and here is not None:
                x, _ = only_one(R[w], here)
                out["old"] += [(k, e, w, x)] if x else []
                n["起点 原来的 j"] += 1
                y, note = narrow(R[w], here, k, e)
                for rule, z in y:
                    say(rule, w, z)
                n["起点 补充"] += 1
                if (k, a) == (9, GOAL) and e % ad.STARTS in LEANS:
                    s = R[w]["flat"][0]
                    out["notes"].append((k, e, w, note, np.concatenate([s[slice(*COLS[BOWL, i])] for i in ("位置", "朝向", "速度")]).tobytes().hex()))
    return out


def shut_out(R, F, k, e):
    """起点 LEANS 的几个编号：原位第 1 个任务步碗就碰着盘子，照原来的规矩进不了共同步 → (核了几对, 问题)。"""
    n, bad = 0, []
    for w in (NOW, ALIGN) if k == 9 and e % ad.STARTS in LEANS else ():
        a, b = arm(GOAL, w), arm(HERE, w)
        if a in R and b in R:
            n += 1
            bad += [f"起点［补充，进不了共同步］{b}：第 1 个任务步碗没有碰着盘子"] if F[b]["held hit"] != 1 else []
            bad += [] if isinstance(common(R[a], R[b], F[a], F[b])[0], str) else [f"起点［补充，进不了共同步］{a} 对 {b}：进了共同步"]
    return n, bad


def same_bowl(notes):
    """同一个起点的几局，仿真状态里碗的 13 个数逐字节相同 → (核了几份, 问题)。"""
    by = {s: [x[4] for x in notes if x[1] % ad.STARTS == s] for s in LEANS}
    return sum(map(len, by.values())), [f"起点［补充，同一个起点的碗］起点 {s}：{len(v)} 局里碗的 13 个数有 {len(set(v))} 种" for s, v in by.items() if len(set(v)) > 1]


def eight():
    """原来的 j 应当没过的，正好这几份。缩小的规模里没有这几个编号，就是 0 份。"""
    return {(9, e, arm(GOAL, w)) for e in SLIP if e < ad.FEW for w in (NOW, ALIGN)}


def exact_eight(old):
    """原来的 j 没过的正好是那几份，而且每份都只差奶酪、酒瓶的朝向；多一份、少一份、原因不同都不行 → 问题。"""
    have, want = [tuple(x[:3]) for x in old], eight()
    bad = [f"［原来的 j］多出来 #{k} {e} 号 {w}" for k, e, w in have if (k, e, w) not in want] + [f"［原来的 j］少了 #{k} {e} 号 {w}" for k, e, w in sorted(want - set(have))]
    bad += ["［原来的 j］有重复的"] if len(set(have)) != len(have) else []
    only = lambda x: all(isinstance(v, tuple) for v in x) and [v[0] for v in x] == [CHEESE, BOTTLE] and all(v[1] == 0 for v in x)
    return bad + [f"［原来的 j］#{k} {e} 号 {w} 不是只差奶酪、酒瓶的朝向" for k, e, w, x in old if not only(x)]


def owed(k, e, lost):
    """这个编号每一条该核多少，只看清单和挪不成的 → Counter。挪手、采样几次要看记录，另数。"""
    A = [w for w in ad.arms(k, e) if w not in lost]
    away, goal = [w for w in A if not w.startswith(HERE)], [w for w in A if w.startswith(GOAL)]
    lean = len(goal) if k == 9 and e % ad.STARTS in LEANS else 0
    return Counter({"局": len(A), "摆场景": len(A), "挪不成的": len(lost), "起点 原位": len(A) - len(away) - 1, "起点 同布局": sum(arm(a, NOW) in away and arm(a, ALIGN) in away for a in (THING, GOAL)), "起点 补充": len(away), "起点 原来的 j": len(away),
                    "碗的 13 个数": lean, "进不了共同步": lean, "随机流": 1, "重新算的任务步": 1, "对调": len(goal), "逐局": len(A), "逐对": len(goal)})


def group_check(R, lost, table, fresh, k, e):
    """同一个编号的几支 {支: 记录}，lost {支: 挪不成的说明} → start_check 那几样，别的几条的问题也并进 bad。遇到不过的接着核，不提前返回。"""
    out = start_check(R, lost, k, e)
    n, bad = out["n"], out["bad"]
    say = lambda what, d: bad.append(f"{what}：{d}") if d else None
    say("该有的几支", [] if sorted([*R, *lost]) == sorted(ad.arms(k, e)) and not any(x.startswith(HERE) for x in lost) else [sorted(R), sorted(lost)])
    for w, r in R.items():
        say(w, one_check(r, fresh, n) + placed_check(r, table))
        n["摆场景"] += 1
    for w, told in lost.items():
        say(w, lost_check(told, table, k, w.split("_")[0], e))
        n["挪不成的"] += 1
    noise = [[x["noise"] for x in r["meta"]["samples"]] for r in R.values()]
    j = min(map(len, noise))
    say("随机流", [] if all(x[:j] == noise[0][:j] for x in noise) else ["第几次采样相同，随机流却不同"])
    n.update({"随机流": 1, "随机流 次": j})
    mine = [r["meta"]["samples"] for w, r in R.items() if w.startswith(HERE)]
    j = min(map(len, mine), default=0)
    say("原位几支重新算的任务步", [] if all([x["task"] for x in s[:j]] == [x["task"] for x in mine[0][:j]] for s in mine) else ["不在同样的任务步"])
    n["重新算的任务步"] += 1
    return out


GONE = ("stops", "far", "turn")                                     # 旧记录里只有“把手感还回去”那个类才写的（登记 p）
NEW = ("moves", "feeds")
SKIP = ("git_commit", "batch", "seconds", "pid")


def same_as_old(rec, old):
    """12 个回归：和旧记录逐列相同（登记 p）→ 不同的。每次采样那五样的摘要另外逐口比。"""
    a, b = rec["meta"], old["meta"]
    d = [k for k in old if k != "meta" and (k not in rec or not hs.same(rec[k], old[k]))]
    d += [k for k in rec if k not in old and k not in FULL]
    d += [k for k in sorted(set(a) | set(b)) if k not in (*SKIP, *GONE, *NEW) and a.get(k) != b.get(k)]
    pick = lambda m: [[x["step"], *(x[k] for k in FED)] for x in m["feeds"]]
    return d + ([] if pick(a) == pick(b) and a["moves"] == [] else ["feeds"])


# ======================================================================
# 一支一份
# ======================================================================
def hits(rec, k):
    """→ (手里的东西碰着目的地的环境步, 机器人碰着目的地的环境步)，从 1 数。25 个子步里有一个就算。只有目的地是东西的指令才数。"""
    j = ad.JOBS[k]
    if j.sites:
        return np.zeros(0, int), np.zeros(0, int)
    other = j.thing if j.goal == BOWL else j.goal                   # contact_mask 永远以碗为一边：另一边是哪一列
    names = rec["contact_bodies"].tolist()
    held = np.flatnonzero(rec["contact_mask"][:, names.index(f"{other}_main")]) + 1 if f"{other}_main" in names else np.zeros(0, int)
    B, C = rec["cap_bodies"].tolist(), rec["cap_contact_body"]
    robot, goal = np.array([b.startswith(ROBOT) for b in B]), np.array([b == f"{j.goal}_main" for b in B])
    on = robot[C[:, 0]] & goal[C[:, 1]] | robot[C[:, 1]] & goal[C[:, 0]] if len(C) else np.zeros(0, bool)
    return held, np.unique(rec["cap_contact_step"][on]).astype(int) + 1


def first_if(cond, start=0):
    """cond[i] 说的是第 i+1 个环境步；从第 start+1 步起第一个成立的步，没有就是 None。"""
    x = np.flatnonzero(cond[start:])
    return int(x[0]) + start + 1 if len(x) else None


def clock(rec, steps):
    """环境步 → 算在第几个任务步上：停着的时候发生的，算在下一个任务步（登记 n）。"""
    steps = np.asarray(steps, int) - 1
    return rec["task"][steps] + (rec["held"][steps] > 0)


def row_at(rec, n):
    """第 n 个任务步做完的那一行；0 是起始。"""
    return 0 if n == 0 else int(np.searchsorted(rec["task"], n)) + 1


def tilt(q0, q1):
    """起始时朝上的那条轴，后来和竖直差多少度。"""
    up = pt.mat(q0).T @ np.array([0.0, 0.0, 1.0])
    return float(np.degrees(np.arccos(np.clip((pt.mat(q1) @ up)[2], -1, 1))))


def facts(rec):
    """一支一份：都从逐步的数组算。步都是环境步；hit 是任务步。"""
    m = rec["meta"]
    k, c, up, T, j = m["instr"], rec["action_cmd"][:, 6], rise(rec), len(rec["action_cmd"]), ad.JOBS[m["instr"]]
    lift = first_if((c > 0) & (up[1:] > ad.LIFT))
    close = first_if(c > 0)
    leave = None if lift is None else first_if(c < 0, lift)
    apart = rec["state_obj_pos"][:, m["state_objects"].index(j.thing)] - rec["state_eef_pos"]      # 东西相对手的位置
    fell = lift is not None and bool((np.linalg.norm(apart[lift + 1: T + 1 if leave is None else leave] - apart[lift], axis=1) > ad.GONE).any())
    won = bool((rec["own"] == 1).any())
    held, robot = hits(rec, k)
    first = lambda s: int(clock(rec, s).min()) if len(s) else None
    a, b, O, Q = spot(rec, THING), spot(rec, GOAL), rec["state_obj_pos"], rec["state_obj_quat"]
    rest = [i for i, o in enumerate(m["state_objects"]) if o not in (j.thing, j.goal)]
    bump = [m["state_objects"][i] for i in rest if 1000 * np.linalg.norm(O[-1, i] - O[0, i]) >= ad.BUMP_MM or tilt(Q[0, i], Q[-1, i]) >= ad.BUMP_DEG]
    return {"success": won, "lift": lift, "close": close, "leave": leave, "second": m["moves"][1]["step"] if len(m["moves"]) > 1 else None, "held hit": first(held), "robot hit": first(robot), "still hit": bool(len(rec["held"]) and any((rec["held"][s - 1] > 0).any() for s in (held, robot) if len(s))),
            "fell": fell, "kind": None if won else KINDS[0] if lift is None else KINDS[1] if fell else KINDS[2] if leave is not None else KINDS[3],
            "gap": None if leave is None else 1000 * float(np.linalg.norm(a[leave - 1] - b[leave - 1])), "bump": bump, "pushed": None if j.sites else 1000 * float(np.linalg.norm(O[-1, m["state_objects"].index(j.goal)] - O[0, m["state_objects"].index(j.goal)])),
            "moves": [{"which": x["which"], "held": x["held"], "near": x["near"], "want": 1000 * float(np.linalg.norm(x["want"])), "got": 1000 * float(np.linalg.norm(x["got"])), "miss": 1000 * float(np.linalg.norm(np.subtract(x["got"], x["want"])))} for x in m["moves"]]}


def common(new, here, f, g):
    """共同步：两局各自第一次碰到目的地、提起来以后第一次张爪，四件里最早的那件往前一步 → (第几个任务步, 谁先, 哪件)；用不了的是 (原因, None, None)。f、g：两局的 facts。"""
    if f["lift"] is None or g["lift"] is None:
        return NO_LIFT, None, None
    if f["leave"] is None or g["leave"] is None:
        return NO_OPEN, None, None
    at = lambda rec, x: {"机器人碰": x["robot hit"], "手里的碰": x["held hit"], "张爪": int(clock(rec, [x["leave"]])[0])}
    A, B = at(new, f), at(here, g)
    n = min(v for x in (A, B) for v in x.values() if v is not None)
    if n - 1 < max(int(clock(new, [f["lift"]])[0]), int(clock(here, [g["lift"]])[0])):
        return EARLY, None, None
    first = [n in A.values(), n in B.values()]
    return n - 1, "同时" if all(first) else "挪了的" if first[0] else "原位的", next(w for w in A if n in (A[w], B[w]))


def pair_of(new, here, f, g, layout, way):
    """同一种做法，挪了的一局和原位的一局 → 几个 G。数不出来的是一句原因。"""
    d = spot(new, layout)[0] - spot(here, layout)[0]
    G = lambda x, y: float((x - y) @ d / (d @ d))
    P, Q, X, Y = new["state_eef_pos"][:, :2], here["state_eef_pos"][:, :2], spot(new, THING), spot(here, THING)
    out = {"d": (1000 * d).tolist(), "sector": int(np.floor(((np.arctan2(d[1], d[0]) + np.pi / SECTORS) % (2 * np.pi)) / (2 * np.pi / SECTORS)))}
    if layout == THING:
        none = f["close"] is None or g["close"] is None
        return dict(out, close=NO_CLOSE if none else G(P[f["close"] - 1], Q[g["close"] - 1]))
    n, who, what = common(new, here, f, g)
    s = None if isinstance(n, str) else (row_at(new, n), row_at(here, n))
    out.update(common=n if s is None else G(P[s[0]], Q[s[1]]), n=None if s is None else n, who=who, what=what)
    no = NO_LIFT if f["lift"] is None or g["lift"] is None else NO_OPEN if f["leave"] is None or g["leave"] is None else None
    a, b = (None, None) if no else (f["leave"] - 1, g["leave"] - 1)
    out.update(hand=no or G(P[a], Q[b]), thing=no or G(X[a], Y[b]), land=no or G(X[-1], Y[-1]))
    if way == NOW:                                                  # 只用原位定时；两支都不停，任务步就是环境步
        t = None if g["lift"] is None else g["lift"] + 8
        miss = NO_LIFT if t is None else SHORT_OF if t >= min(len(P), len(Q)) else None
        out.update(eighth=miss or G(P[t], Q[t]), touched=None if miss else any(v is not None and v <= t for x in (f, g) for v in (x["held hit"], x["robot hit"])))
    return out


def row_of(R, lost, k, e):
    """一个编号一行。挪不成的那几支是 None。"""
    F = {w: facts(r) for w, r in R.items()}
    pairs = {arm(a, w): pair_of(R[arm(a, w)], R[arm(HERE, w)], F[arm(a, w)], F[arm(HERE, w)], a, w) for a in (THING, GOAL) for w in (NOW, ALIGN) if arm(a, w) in R}
    return {"instr": k, "episode": e, "start": e % ad.STARTS, "arms": {**F, **dict.fromkeys(lost)}, "pairs": pairs}


def steps_of(rows):
    """逐局的几个步号、逐对的共同步，另写的脚本要一个一个对上 → {逐局: {支 #几 编号: […]}, 逐对: {…}}，次序照 STEP_NAMES。"""
    out = {"逐局": {}, "逐对": {}}
    for r in rows:
        at = lambda w, r=r: f"{w} #{r['instr']} {r['episode']}"
        out["逐局"] |= {at(w): [x[i] for i in ("lift", "leave", "second", "held hit", "robot hit")] for w, x in r["arms"].items() if x}
        out["逐对"] |= {at(w): [x["common"] if x["n"] is None else x["n"], x["who"], x["what"]] for w, x in r["pairs"].items() if "common" in x}
    return out


# ======================================================================
# 判据、预测、读法
# ======================================================================
def picks():
    return np.random.default_rng(ad.CI_SEED).integers(0, ad.STARTS, (ad.DRAWS, len(SHORT), ad.STARTS))


def boot(values, starts, pick):
    """按起点整簇重抽的平均 → [抽了几次]。有一次一个都没抽到 → 全是 NaN。"""
    tot, cnt = np.bincount(starts, values, ad.STARTS), np.bincount(starts, None, ad.STARTS)
    c = cnt[pick].sum(1)
    return tot[pick].sum(1) / c if c.all() else np.full(len(pick), np.nan)


def won(rows, a, b, k, most):
    """这条指令里两支都有的配对 [(起点, a 做成, b 做成)]；most：只用前几个编号。"""
    return [(r["start"], int(r["arms"][a]["success"]), int(r["arms"][b]["success"])) for r in rows if r["instr"] == k and r["episode"] < most and r["arms"].get(a) and r["arms"].get(b)]


def contrast(rows, a, b, pick, instr, most):
    """a − b：每条指令内先算差，再等权平均；差是精确分数。有一条一对都没有 → None。"""
    each, point, draw = {}, [], []
    for k in instr:
        g = won(rows, a, b, k, most)
        if not g:
            return None
        d = [x - y for _, x, y in g]
        draw.append(boot(np.array(d, float), np.array([s for s, _, _ in g]), pick[:, k]))
        point.append(Fraction(sum(d), len(d)))
        lost, up = sum(x < 0 for x in d), sum(x > 0 for x in d)
        each[k] = {"n": len(g), "a": sum(x for _, x, _ in g), "b": sum(y for _, _, y in g), "lost": lost, "won": up, "diff": float(point[-1]), "exact": [point[-1].numerator, point[-1].denominator], "ci": np.quantile(draw[-1], [0.025, 0.975]).tolist(), "p": mcnemar_exact(up, lost)}
    f = sum(point) / len(point)
    return {**{x: sum(v[x] for v in each.values()) for x in ("n", "a", "b", "lost", "won")}, "diff": float(f), "exact": [f.numerator, f.denominator], "ci": np.quantile(np.mean(draw, axis=0), [0.025, 0.975]).tolist(), "each": each}


PAIRS = {                                                           # 名字：(前者, 后者, 哪几条, 只用前几个编号)
    "1a": (arm(THING, ALIGN), arm(HERE, NOW), ad.WHO[THING], "FEW"), "1b": (arm(THING, ALIGN), arm(THING, NOW), ad.WHO[THING], "FEW"),
    "2a": (arm(GOAL, ALIGN), arm(HERE, NOW), ad.WHO[GOAL], "FEW"), "2b": (arm(GOAL, ALIGN), arm(GOAL, NOW), ad.WHO[GOAL], "FEW"),
    "3": (arm(HERE, ALIGN), arm(HERE, NOW), ad.INSTR, "MANY"),
    "停的代价": (arm(HERE, STOP), arm(HERE, NOW), ad.INSTR, "FEW"), "停之外": (arm(HERE, ALIGN), arm(HERE, STOP), ad.INSTR, "FEW"),
    "挪要抓的掉多少": (arm(THING, NOW), arm(HERE, NOW), ad.WHO[THING], "FEW"), "挪目的地掉多少": (arm(GOAL, NOW), arm(HERE, NOW), ad.WHO[GOAL], "FEW")}
SAY = {"1a": "挪了要抓的：对准 − 原位·现在", "1b": "挪了要抓的：对准 − 现在", "2a": "挪了目的地：对准 − 原位·现在", "2b": "挪了目的地：对准 − 现在", "3": "原位：对准 − 现在",
       "停的代价": "原位：只停 − 现在", "停之外": "原位：对准 − 只停", "挪要抓的掉多少": "挪了要抓的·现在 − 原位·现在", "挪目的地掉多少": "挪了目的地·现在 − 原位·现在"}
LINE = {"1a": ad.NEAR_BY, "1b": ad.USEFUL, "2a": ad.NEAR_BY, "2b": ad.USEFUL, "3": ad.HARMLESS}
GS = {THING: ("close",), GOAL: ("common", "hand", "thing", "land", "eighth")}
G_SAY = {"close": "合爪以前，手", "common": "**共同步，手**", "hand": "张爪以前，手", "thing": "张爪以前，手里的东西", "land": "东西最后落在哪", "eighth": "原位提起来以后第 8 步，手"}


def follow(rows, k, layout, way, what, pick):
    """一个 G：每对先算自己的，再平均，区间按起点整簇重抽。→ {n, starts, mean, ci, out: 没进去的各多少}；没有这一支 → None。"""
    P = [(r["start"], r["pairs"][arm(layout, way)][what]) for r in rows if r["instr"] == k and what in r["pairs"].get(arm(layout, way), {})]
    if not P:
        return None
    use = [(s, v) for s, v in P if not isinstance(v, str)]
    v, s = np.array([v for _, v in use]), np.array([s for s, _ in use], int)
    return {"all": len(P), "n": len(use), "starts": len(set(s.tolist())), "mean": float(v.mean()) if len(v) else None, "ci": np.quantile(boot(v, s, pick[:, k]), [0.025, 0.975]).tolist() if len(v) else None, "out": dict(Counter(v for _, v in P if isinstance(v, str)))}


def read_g(x):
    """照第 5 节读。"""
    if x["n"] < ad.PAIRS or x["starts"] < ad.SPREAD or np.isnan(x["ci"]).any():
        return "不到 50 对或者 25 个起点，不判"
    lo, hi = x["ci"]
    if hi < ad.WEAK:
        return "正向跟随弱" + ("；反着走" if hi < 0 else "")
    return "正向跟随强" if lo > ad.STRONG else "说不清"


def tests(rows):
    pick = picks()
    P = {n: contrast(rows, a, b, pick, ks, getattr(ad, most)) for n, (a, b, ks, most) in PAIRS.items()}
    half = {n: bool(100 * P[n]["ci"][0] > LINE[n]) for n in LINE}
    ok = {"1": half["1a"] and half["1b"], "2": half["2a"] and half["2b"], "3": half["3"]}
    G = {f"#{k} {arm(a, w)} {x}": follow(rows, k, a, w, x, pick) for a in (THING, GOAL) for k in ad.WHO[a] for w in (NOW, ALIGN) for x in GS[a] if x != "eighth" or w == NOW}
    keep = {}
    for k in ad.WHO[GOAL]:
        g = [r["pairs"][arm(GOAL, NOW)] for r in rows if r["instr"] == k and arm(GOAL, NOW) in r["pairs"]]
        use = [x for x in g if not isinstance(x["common"], str)]
        keep[k] = {"who": dict(Counter(x["who"] for x in use)), "what": dict(Counter(x["what"] for x in use)), "sector": [sum(x["sector"] == i for x in use) for i in range(SECTORS)], "every sector": [sum(x["sector"] == i for x in g) for i in range(SECTORS)], "touched": sum(bool(x["touched"]) for x in g)}
    return {"pairs": P, "half": half, "ok": ok, "G": G, "read": {k: read_g(G[f"#{k} {arm(GOAL, NOW)} common"]) for k in ad.WHO[GOAL]}, "keep": keep}


half_of = lambda v: float(np.median(v)) if len(v) else None
nine_of = lambda v: float(np.quantile(v, 0.9)) if len(v) else None


def describe(rows):
    """只描述、不判的，每一支每条指令一格：{"支 #几": {...}}。"""
    out = {}
    for a, w, ks in ad.runs():
        for k, most in ks.items():
            mine = [r for r in rows if r["instr"] == k and arm(a, w) in r["arms"]]
            g = [r["arms"][arm(a, w)] for r in mine if r["arms"][arm(a, w)]]
            c = {"asked": len(mine), "n": len(g), "won": sum(x["success"] for x in g), "lost ids": [r["episode"] for r in mine if not r["arms"][arm(a, w)]], **{f"kind {x}": sum(y["kind"] == x for y in g) for x in KINDS}, "fell": sum(x["fell"] for x in g),
                 "gap": half_of([x["gap"] for x in g if x["gap"] is not None]), "gap nine": nine_of([x["gap"] for x in g if x["gap"] is not None]), "bump": sum(bool(x["bump"]) for x in g), "still hit": sum(x["still hit"] for x in g),
                 "pushed": half_of([x["pushed"] for x in g if x["pushed"] is not None]), "pushed far": sum(x["pushed"] is not None and x["pushed"] >= ad.BUMP_MM for x in g), "first few": sum(r["arms"][arm(a, w)]["success"] for r in mine if r["episode"] < ad.FEW and r["arms"][arm(a, w)])}
            for which in (THING, GOAL) if w != NOW else ():
                v = [x for y in g for x in y["moves"] if x["which"] == which]
                c[which] = {"n": len(v), "far": sum(not x["near"] for x in v), "held": half_of([x["held"] for x in v]), "want": half_of([x["want"] for x in v]), "got": half_of([x["got"] for x in v]), "miss": half_of([x["miss"] for x in v]), "miss nine": nine_of([x["miss"] for x in v]), "miss most": max((x["miss"] for x in v), default=None)}
            out[f"{arm(a, w)} #{k}"] = c
    return out


def kept_up(rows):
    """照 E1 的算法（登记 r）：原位·现在做成的里面，挪了以后也做成的 → {"支 #几": [几个, 几个里面]}。"""
    out = {}
    for a in (THING, GOAL):
        for k in ad.WHO[a]:
            for w in (NOW, ALIGN):
                g = won(rows, arm(a, w), arm(HERE, NOW), k, ad.FEW)
                out[f"{arm(a, w)} #{k}"] = [sum(x and y for _, x, y in g), sum(y for _, _, y in g)]
    return out


def predictions(T, D):
    """按点估计、不舍入判，区间含两端。→ [[谁, 内容, 数, 判定]]。第 1 问不够判的，那条预测也不判。"""
    P, ok, G = {k: 100 * Fraction(*v["exact"]) for k, v in T["pairs"].items()}, T["ok"], T["G"]
    say, num, within = lambda x: "成立" if x else "不成立", lambda v: f"{float(v):+.2f}", lambda v, a, b: Fraction(a) <= Fraction(v) <= Fraction(b)
    words = lambda i: f"第 {i} 条{'过' if ok[str(i)] else '没过'}"
    g = {k: G[f"#{k} {arm(GOAL, NOW)} common"]["mean"] for k in ad.WHO[GOAL]}
    enough = all(not v.startswith("不到") for v in T["read"].values())
    rel = [G[f"#{k} {arm(GOAL, ALIGN)} hand"]["mean"] for k in ad.WHO[GOAL]]
    mean = None if None in rel else sum(map(Fraction, rel)) / len(rel)
    c = D[f"{arm(GOAL, NOW)} #9"]
    share, nine = Fraction(100 * c["won"], c["n"] or 1), 100 * Fraction(*T["pairs"]["2b"]["each"][9]["exact"])
    both = lambda lo, hi: "算不了" if mean is None else say(within(mean, lo, hi))
    shown = "—" if mean is None else f"{float(mean):.3f}"
    return [["Claude 1", "第 1 条过，差在 −8～+3 之间", f"{num(P['1a'])}，{words(1)}", say(ok["1"] and within(P["1a"], -8, 3))],
            ["Claude 2", "第 2 条过，差在 −9～+3 之间", f"{num(P['2a'])}，{words(2)}", say(ok["2"] and within(P["2a"], -9, 3))],
            ["Claude 3", "第 3 条过，差在 −2.5～+4 之间", f"{num(P['3'])}，{words(3)}", say(ok["3"] and within(P["3"], "-5/2", 4))],
            ["Claude 4", "共同步的 G，#7 在 −0.1～+0.15 之间，#9 在 0～+0.3 之间", "，".join(f"#{k} {'—' if v is None else f'{v:+.3f}'}" for k, v in g.items()), say(within(g[7], "-1/10", "3/20") and within(g[9], 0, "3/10")) if enough else "不够判"],
            ["Claude 5", "挪了目的地、照现在的做法，#9 做成不超过 25%", f"{c['won']}/{c['n']} = {float(share):.1f}%", say(share <= 25)],
            ["Claude 6", "对准以后，放手位置的 G（挪了目的地），#7、#9 的平均在 0.85～1.10 之间", shown, both("17/20", "11/10")],
            ["Claude 7", "同一个布局，对准 − 现在：挪了要抓的在 +42～+64，挪了目的地在 +35～+68", f"{num(P['1b'])}，{num(P['2b'])}", say(within(P["1b"], 42, 64) and within(P["2b"], 35, 68))],
            ["Astra 1", "挪抓取物，对准相对原位现在，等权差 −16～−3", num(P["1a"]), say(within(P["1a"], -16, -3))],
            ["Astra 2", "挪目的地，同一口径 −12～+1", num(P["2a"]), say(within(P["2a"], -12, 1))],
            ["Astra 3", "原位对准 − 现在，等权差 −6～+1", num(P["3"]), say(within(P["3"], -6, 1))],
            ["Astra 4", "#9 挪盘子、照现在，任务成功率低于 40%", f"{float(share):.1f}%", say(share < 40)],
            ["Astra 5", "挪目的地、对准，#7 和 #9 的放手 G 等权在 0.70～1.12", shown, both("7/10", "28/25")],
            ["Astra 6", "#9 挪盘子后，对准比同布局现在高至少 25 点", num(nine), say(nine >= 25)]]


def reading(T):
    """第 7 节，事先说好怎么读。→ [[看到什么, 怎么读]]，几行可以同时算。"""
    ok, out = T["ok"], []
    if all(ok.values()):
        out.append(["三条都过", "可以提议写成一个开关，默认关。由 Jingqi 定"])
    if ok["1"] and not ok["2"]:
        out.append(["第 1 条过，第 2 条没过", "抓这半边行，放那半边不行，不装。看是没挪到、没跟着走，还是跟着走了也放不成"])
    if not ok["3"]:
        out.append(["第 3 条没过", "不装。看“只停”那支：差在停，还是差在停以外的"])
    if not ok["1"]:
        out.append(["第 1 条没过", "没过就是没过，差是正的也一样，不加回合，不改判据。三件事并着看，再写明区间多宽"])
    for k, v in T["read"].items():
        if v.startswith("正向跟随弱"):
            out.append([f"第 1 问，#{k} 正向跟随弱", "在能比的这些对里，手没有明显跟着目的地走。不写“模型没读过坐标”"])
        if v == "正向跟随强" or "反着走" in v:
            out.append([f"第 1 问，#{k} {'反着走' if '反着走' in v else '正向跟随强'}", "它用了看到的坐标，旧记录那条线索不能推到 5 厘米"])
    return out


def report(rows):
    T, D = tests(rows), describe(rows)
    return {"tests": T, "arms": D, "kept up": kept_up(rows), "passed": all(T["ok"].values()), "predictions": predictions(T, D), "read": reading(T)}


def numbers(rep):
    """报表里的数，摊平成 {名字: 数}：另写的脚本从原始记录重算，要全都对得上。"""
    T, out = rep["tests"], {"过没过": rep["passed"], **{f"第 {k} 条": v for k, v in rep["tests"]["ok"].items()}, **{f"半条 {k}": v for k, v in rep["tests"]["half"].items()}, **{f"读 #{k}": v for k, v in rep["tests"]["read"].items()}}
    for p, v in T["pairs"].items():
        out.update({f"{p} {x}": v[x] for x in ("n", "a", "b", "lost", "won", "diff")} | {f"{p} lo": v["ci"][0], f"{p} hi": v["ci"][1]})
        for k, c in v["each"].items():
            out.update({f"{p} #{k} {x}": c[x] for x in ("n", "a", "b", "lost", "won", "diff", "p")} | {f"{p} #{k} lo": c["ci"][0], f"{p} #{k} hi": c["ci"][1]})
    for n, x in T["G"].items():
        out.update({f"G {n} {y}": x[y] for y in ("all", "n", "starts", "mean")} | {f"G {n} lo": x["ci"][0] if x["ci"] else None, f"G {n} hi": x["ci"][1] if x["ci"] else None} | {f"G {n} {w}": c for w, c in x["out"].items()})
    for k, x in T["keep"].items():
        out.update({f"共同步 #{k} {w}": c for y in ("who", "what") for w, c in x[y].items()} | {f"共同步 #{k} {y} {i}": c for y in ("sector", "every sector") for i, c in enumerate(x[y])} | {f"共同步 #{k} 第 8 步碰过": x["touched"]})
    for n, c in rep["arms"].items():
        for x, v in c.items():
            out.update({f"{n} {x} {y}": z for y, z in v.items()} if isinstance(v, dict) else {f"{n} {x}": len(v) if isinstance(v, list) else v})
    out.update({f"照 E1 {n} {y}": z for n, v in rep["kept up"].items() for y, z in zip(("也做成", "原来做成"), v)})
    return out | {f"预测 {w}": v for w, _, _, v in rep["predictions"]}


# ======================================================================
# 报表
# ======================================================================
def name(a, w):
    return f"{ad.LAYOUTS[a]}·{ad.WAYS[w]}"


def lines(rep, notes=()):
    T, D, out = rep["tests"], rep["arms"], []
    pct, ci, one = lambda v: f"{100 * v:+.1f}", lambda c: f"{100 * c[0]:+.1f}～{100 * c[1]:+.1f}", lambda v: "—" if v is None else f"{v:.1f}"
    g2 = lambda x: ["—", "—"] if x is None or x["mean"] is None else [f"{x['mean']:+.3f}", f"{x['ci'][0]:+.3f}～{x['ci'][1]:+.3f}"]
    short = lambda k: f"#{k} {SHORT[k]}"
    # 第 1 问
    out += ["## 第 1 问：目的地挪了，照现在的做法，手跟不跟着走", ""]
    body = [[short(k), *g2(T["G"][f"#{k} {arm(GOAL, NOW)} common"]), T["G"][f"#{k} {arm(GOAL, NOW)} common"]["n"], T["G"][f"#{k} {arm(GOAL, NOW)} common"]["starts"], f"**{T['read'][k]}**"] for k in ad.WHO[GOAL]]
    out += hs.table(["", "共同步的 G", "95% 区间", "几对", "几个起点", "照第 5 节读"], body)
    out += ["没进去的（不记成 0，做成率的分母里照留）：", "", *hs.table(["", "一共几对", NO_LIFT, NO_OPEN, EARLY], [[short(k), x["all"], *(x["out"].get(y, 0) for y in (NO_LIFT, NO_OPEN, EARLY))] for k in ad.WHO[GOAL] for x in [T["G"][f"#{k} {arm(GOAL, NOW)} common"]]])]
    out += ["旁证，并列报，不换主数：", "", *hs.table(["", "量在哪", "G", "95% 区间", "几对", "没进去的"], [[short(k), G_SAY[y], *g2(x), x["n"], "、".join(f"{a} {b}" for a, b in x["out"].items()) or "没有"] for k in ad.WHO[GOAL] for y in GS[GOAL] for x in [T["G"][f"#{k} {arm(GOAL, NOW)} {y}"]]])]
    out += [f"{short(k)}：原位提起来以后第 8 步，算得了 {T['G'][f'#{k} {arm(GOAL, NOW)} eighth']['n']} 对，其中那时已经碰过目的地的 {T['keep'][k]['touched']} 对。" for k in ad.WHO[GOAL]] + [""]
    out += hs.table(["能比的这些对", "谁先", "哪件先", "挪的方向，8 个扇区（从 +x 起逆时针）", "全部的对，同样 8 个扇区"], [[short(k), *("、".join(f"{a} {b}" for a, b in sorted(x[y].items())) or "—" for y in ("who", "what")), " / ".join(map(str, x["sector"])), " / ".join(map(str, x["every sector"]))] for k, x in T["keep"].items()])
    # 判据
    mark = lambda b: "过" if b else "没过"
    out += ["## 三条判据", "", *hs.table(["", "结果"], [["第 1 条：挪了要抓的（#1、#2、#7），两半都要过", f"**{mark(T['ok']['1'])}**"], ["第 2 条：挪了目的地（#7、#9），两半都要过", f"**{mark(T['ok']['2'])}**"], ["第 3 条：原位，不带坏", f"**{mark(T['ok']['3'])}**"], ["三条都过", f"**{mark(rep['passed'])}**"]])]
    head = ["", "几对", "前者 / 后者做成", "差（百分点）", "95% 区间", "后者成、前者没成", "前者成、后者没成"]
    line = lambda n, v: [n, v["n"], f"{v['a']} / {v['b']}", pct(v["diff"]), ci(v["ci"]), v["lost"], v["won"]]
    out += hs.table([*head, "要下界高于", ""], [[*line(SAY[n], T["pairs"][n]), LINE[n], mark(T["half"][n])] for n in LINE])
    out += ["## 事先说好怎么读", "", *hs.table(["看到什么", "怎么读"], rep["read"])]
    out += ["## 预测", "", *hs.table(["", "内容", "数", "判定"], rep["predictions"])]
    # 三件事
    three = []
    for a in (THING, GOAL):
        for k in ad.WHO[a]:
            for w in (NOW, ALIGN):
                x, c = D[f"{arm(a, w)} #{k}"], T["G"][f"#{k} {arm(a, w)} {'close' if a == THING else 'hand'}"]
                v = x.get(a)
                three.append([short(k), name(a, w), "不挪手" if v is None else f"{v['n']} 次，想 {one(v['want'])}，差 {one(v['miss'])}", g2(c)[0], g2(c)[1], c["n"], f"{x['first few'] if a == GOAL and w == NOW else x['won']} / {x['n'] if not (a == GOAL and w == NOW) else T['pairs']['2b']['each'][k]['n']}"])
    out += ["## 三件事分开报：挪到了、跟着走、做成了", "", "挪到了看对着被挪那样的那一次（中位，毫米）；跟着走，挪了要抓的看合爪以前的手，挪了目的地看张爪以前的手，1 是完全跟着；做成了只数前 200 个编号里挪得成的。", "", *hs.table(["", "", "挪到了", "跟着走 G", "95% 区间", "几对", "做成"], three)]
    # 每条指令
    out += ["## 每条指令每种做法做成多少", "", *hs.table(["指令", *(name(a, w) for a, w, _ in ad.runs())], [[short(k), *(f"{D[y]['won']}/{D[y]['n']}" if y in D else "" for a, w, _ in ad.runs() for y in [f"{arm(a, w)} #{k}"])] for k in ad.INSTR])]
    out += ["## 每条指令的差（只描述，没有做多重比较校正）", "", *hs.table([*head, "McNemar"], [[*line(f"{SAY[n]}，{short(k)}", c), f"{c['p']:.4f}"] for n, v in T["pairs"].items() for k, c in v["each"].items()])]
    out += ["## 停的代价，和停以外的（只描述，前 200 对）", "", "对准 − 只停：平移、换输入、第二次停的时刻不同，合在一起的差，不能单算到平移头上。后两行是照现在的做法，挪一下掉多少。", "", *hs.table(head, [line(SAY[n], v) for n, v in T["pairs"].items() if n not in LINE])]
    out += ["## 照 E1 的算法（只作对照）", "", "原位·现在做成的里面，挪了以后也做成的。那条线对 #7 不公平：什么都不挪，换个种子重跑也只有 67% 再做成。", "", *hs.table(["", "现在", "对准"], [[f"{ad.LAYOUTS[a]}，{short(k)}", *(f"{x}/{y} = {100 * x / y:.0f}%" if y else "—" for w in (NOW, ALIGN) for x, y in [rep["kept up"][f"{arm(a, w)} #{k}"]])] for a in (THING, GOAL) for k in ad.WHO[a]])]
    # 没做成的、挪手、碰倒
    cells = [(f"{name(a, w)}，{short(k)}", D[f"{arm(a, w)} #{k}"], w) for a, w, ks in ad.runs() for k in ks]
    out += ["## 没做成的分四样；放手时离目的地多远", "", *hs.table(["", "没做成", *KINDS, "掉过东西的（做没做成都算）", "放手时东西离目的地，中位 / 九成（毫米）"], [[n, c["n"] - c["won"], *(c[f"kind {x}"] for x in KINDS), c["fell"], f"{one(c['gap'])} / {one(c['gap nine'])}"] for n, c, _ in cells])]
    out += ["## 每次挪手（毫米，中位）", "", "“只停”想挪的是 0，差的就是手停着的时候自己漂了多少。", "", *hs.table(["", "对着", "几次", "想挪", "实际挪", "差：中位 / 九成 / 最大", "停几步", "40 步没到位"], [[n, {THING: "要抓的", GOAL: "目的地"}[x], c[x]["n"], one(c[x]["want"]), one(c[x]["got"]), f"{one(c[x]['miss'])} / {one(c[x]['miss nine'])} / {one(c[x]['miss most'])}", one(c[x]["held"]), c[x]["far"]] for n, c, w in cells if w != NOW for x in (THING, GOAL)])]
    out += ["## 碰到别的东西、目的地自己挪了、停着的时候碰到目的地", "", *hs.table(["", "几局", "别的东西挪了 2 厘米以上或者倒了", "目的地自己挪了，中位（毫米）", "其中 2 厘米以上", "停着的时候碰着目的地"], [[n, c["n"], c["bump"], one(c["pushed"]), "—" if c["pushed"] is None else c["pushed far"], "—" if w == NOW or c["pushed"] is None else c["still hit"]] for n, c, w in cells])]
    lost = [f"{n} {c['lost ids']}" for n, c, _ in cells if c["lost ids"]]
    out += ["## 挪不成的编号，和起点放过的", "", "10 个方向都不过、两种做法都不算的：" + ("；".join(lost) or "没有") + "。", "",
            "照 j 的补充放过的：#9 挪盘子，原位时碗正靠着盘子，盘子一挪开自己落下去。碗的速度不设限度，照实列；别的五样每个分量的绝对差要 < 1e-12，朝向是记录里的和仿真状态里的取大的那个。", ""]
    six = lambda v: " / ".join(f"{x:.1e}" for x in v)
    out += hs.table(["编号", "", "碗，记录里：毫米 / 度", "碗，仿真状态里：毫米 / 度", "碗的速度，6 个分量的差", *FIVE.values()], [[e, w, *(f"{x[c][0]:.4f} / {x[c][1]:.3f}" for c in ("记录", "仿真状态") for x in [y["碗"]]), six(y["碗"]["速度"]), *(f"{v:.1e}" if v else "0" for v in y["五样"].values())] for _, e, w, y, *_ in notes])
    return out


if __name__ == "__main__":
    from cerebel.evaluation import align_synth
    align_synth.main()
