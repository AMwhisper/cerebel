"""停、继续、换、取消 · 乙的核对和评分（设计见 docs/gen2/stop_go.md 第 12～15 节）。只用 numpy，离线读逐步记录，不载入中间层：该是什么样，都从命令、状态、谓词另推。

时间：第 s 步从 1 数，按步的数组第 s 步在第 s−1 行，State 的第 s 行是第 s 步执行之后。第 t 步 = 喊停（取消）之前的最后一步。
basic_check   基本指令同编号的几支：各自前后对得上（沿用 pause_stats），停点、分母另算，前缀逐位相同，C 和 D 重算那一次同一次随机流，停住的命令另算
walk          整串：照剧情一步步推这一回合该怎么走 → 每一步该是什么、该发什么命令、该报什么事、在哪一步结束。不看记录里"哪个阶段"那几列，推完再和它们比
chain_check   一个整串记录和 walk 比；chain_group 同编号几支互相比
contrast      两支之差：每条指令内按 50 个起点整簇重抽，11 条等权，10,000 次，三支、各个差共用同一批抽样，分母跟着重算
"""
from collections import Counter
from fractions import Fraction

import numpy as np

from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pause_stats as pt
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation import retreat_stats as rt
from cerebel.evaluation import stopgo_b_design as bd
from cerebel.evaluation.follow import mcnemar_exact
from cerebel.evaluation.pause_design import leftover
from cerebel.evaluation.pickwait_design import CODES, PICK, STOVE
from cerebel.evaluation.pickwait_stats import quat_turn
from cerebel.evaluation.redirect_design import BOWL, SOURCES, TEXT
from cerebel.evaluation.stopgo_stats import HANDS, hand_states

TOL = 1e-9
SEED_STEP, LIMIT = 1_000_000, 990                                   # 每件活的随机流；整回合最多几步
LIFT, LIFT_MIN, GRIP_MIN, WINDOW, REST, UP, LEAST, UP_STEPS, CHUNK, TEN = 0.03, 0.015, 0.002, 10, 60, 0.06, 0.05, 20, 8, 10      # 照各专题写死的数另抄一份，单元测试核对
MOST = {"pick": 300, "place": 240, "fire": 300}
STAGES = ("拿起，合爪以前", "拿起，合爪以后", "停着等", "放，张爪以前", "放，张爪以后", "停满", "抬手", "移位", "开炉子")
PHASE = {"pick": "act", "place": "act", "fire": "act", "wait": "wait", "rest": "rest", "lift": "lift", "move": "reposition"}      # 这一层报的 phase 该叫什么
CHAIN = ("stage", "hold", "phase", "instr", "sampled", "count", "lift", "hand", "pred1", "pred5", "pred9", "pred_stove")
ROWS = ("stage", "hold", "phase", "instr", "sampled", "lift", "pause", "count")
UNSURE = "handback:unsure:"


# ======================================================================
# 基本指令
# ======================================================================
def first_of(rec):
    """谓词首次成立的任务步，从逐步的谓词另算。"""
    hit = np.flatnonzero(rec["own"] == 1)
    return int(rec["task"][hit[0]]) if len(hit) else None


def basic_check(R, U, on, fresh):
    """同一条指令、同一编号的几支 {支: 记录} → (数了多少, 问题)。U：重新生成的随机表；on：存盘的分母里有没有它；fresh：{种子: 刚设成这个种子的随机流的摘要}。"""
    a, n, bad = R["A"], Counter(), []
    say = lambda what, d: bad.append(f"{what}：{d}") if d else None
    m = a["meta"]
    t = 1 + int(np.floor(U[m["instr"], m["episode"]] * bd.CAPS[m["instr"]]))
    say("停点", [] if all(r["meta"]["t"] == t for r in R.values()) else [t, {w: r["meta"]["t"] for w, r in R.items()}])
    due = first_of(a) is None or first_of(a) > t
    say("分母", [] if due == on and set(R) == ({"A", "C", "D"} if due else {"A"}) else [f"到点还在做：{due}，存盘的 {on}，跑了 {sorted(R)}"])
    for w, r in R.items():
        say(f"{w} 自己对不上", pt.self_check(r if w != "A" else dict(r, meta=dict(r["meta"], t=None))))
        say(f"{w} 的种子", [] if r["meta"]["samples"] and r["meta"]["samples"][0]["noise"] == fresh[r["meta"]["seed"]] else ["第一次采样的随机流不是这个种子的"])
        T, told = len(r["action_cmd"]), [(x["step"], x["kind"]) for x in r["meta"]["events"] if x["kind"] != "stalled"]
        want = ([(t, "paused"), (t + bd.HOLD, "unpaused")] if w == "C" else []) + [(T, r["meta"]["finish"])]
        say(f"{w} 报的事", [] if told == want and [(x["step"], x["kind"]) for x in r["meta"]["layer"]] == want[:-1] else [told, want])
    if bad:
        return n, bad
    for w in sorted(set(R) - {"A"}):
        before = lambda x: [y for y in x["meta"]["samples"] if y["step"] <= t]
        say(f"前缀 {w} 对 A", pt.prefix(R[w], a, t) + ([] if before(R[w]) == before(a) else ["samples"]))
        n["prefix"] += t
    if due:
        c, d = R["C"], R["D"]
        k, gap = pt.hold_gap(c)
        say("停住的命令", [] if k == bd.HOLD and gap < pt.TOL else [f"{k} 步，最大差 {gap:.1e}"])
        i = c["meta"]["layer"][1]["info"]
        say("继续时报的", [] if (i["steps"], i["switched"], i["voided"]) == (bd.HOLD, None, []) else [i])
        again = {w: next(x for x in R[w]["meta"]["samples"] if x["task"] == t + 1) for w in "CD"}
        say("随机流", [] if again["C"]["noise"] == again["D"]["noise"] and again["C"]["step"] == t + bd.HOLD + 1 and again["D"]["step"] == t + 1 else ["C 和 D 重算那一次的随机流不同，或者不在那一步"])
        noise = [[x["noise"] for x in r["meta"]["samples"]] for r in R.values()]
        k = min(map(len, noise))
        say("随机流", [] if all(x[:k] == noise[0][:k] for x in noise) else ["第几次采样相同，随机流却不同"])
        if leftover(t) == 0:
            k, x = pt.whole(d, a)
            say("没有剩下的动作，D 应当和 A 整条相同", x)
            n["whole"] += k
        n.update(hold=bd.HOLD, noise=len(noise[0][:k]))
    return n, bad


# ======================================================================
# 整串：照剧情推一遍
# ======================================================================
class Mover:
    """移位该怎么走：先抬到 max(此刻, 目标) 的高度，再平移，再降，再转。每步走完看到没到，或者走满 60 步。"""

    def __init__(self, p, q, region):
        self.tp, self.tq = np.asarray(region["pos_mean"], float), np.asarray(region["quat_mean_xyzw"], float)
        top = max(p[2], self.tp[2])
        self.goals, self.i, self.k = (((*p[:2], top), q), ((*self.tp[:2], top), q), (self.tp, q), (self.tp, self.tq)), 0, 0
        self.over = self._on(p, q)

    def _on(self, p, q):
        g = lambda: np.asarray(self.goals[self.i][0], float)
        near = lambda: np.linalg.norm(quat_turn(self.tq, q)) < rt.ANG_TOL if self.i == 3 else np.linalg.norm(p[:2] - g()[:2]) < rt.POS_TOL if self.i == 1 else abs(p[2] - g()[2]) < rt.POS_TOL
        while self.i < 4 and (self.k >= rt.PHASE_MAX or near()):
            self.i, self.k = self.i + 1, 0
        return self.i == 4

    def step(self, p, q):
        self.k += 1
        self.over = self._on(p, q)


def walk(rec, region):
    """→ 这一回合该怎么走。只看状态、实发的命令、四个谓词，和清单里的支、停点、去向。
    rows 每一步该记的那几列；goals 每一步的命令：None = 策略的动作，否则 (目标位置, 目标朝向, 爪子)；events 该报的事 [(步, 哪种, 理由, 窗口)]；finish、steps 怎么结束、第几步；
    at[s] 第 s 步结清以后在做什么（STAGES 里的一个，都做完了是 None）；ended 最后一件报完成或者交还的步。"""
    m, cmd, P, Q, T = rec["meta"], rec["action_cmd"], rec["state_eef_pos"], rec["state_eef_quat"], len(rec["action_cmd"])
    arm, t, k = m["arm"], m["t"], m["target"]
    bowl, q = rec["state_obj_pos"][:, m["state_objects"].index(BOWL), 2], rec["state_gripper_qpos"]
    firm = (q[:, 0] - q[:, 1] >= GRIP_MIN) & (bowl - bowl[0] > LIFT_MIN)
    pred = {"place": np.asarray(rec[f"pred{k}"], bool), "fire": np.asarray(rec["pred_stove"], bool)}
    code = {"pick": 0, "place": CODES.index(TEXT[k]), "fire": CODES.index(STOVE)}
    x = {"rows": {y: [] for y in ROWS}, "goals": [], "events": [], "finish": None, "at": [STAGES[0]], "ended": None, "lifts": [], "lock": None, "begins": [(0, "pick")], "dones": [], "said": [(0, PICK)], "samples": [], "caught": None}
    x.update(dict.fromkeys(("f", "picked", "asked", "placed", "rested", "lit", "stop", "lost", "opened", "shut")))
    ph, stage, n, c, queue, live = "pick", 0, 0, 0, 0, 0              # 在做什么；第几件；这件走了几步；连续成立几步；手上还剩几个动作；f 或最后一件完成以后没停的几步
    anchor, mover, state, held, watch = None, None, "run", 0, False   # 停住的参照；移位；run / paused / dead / dropped；停的第几步；停的时候要不要一直查
    said = lambda s, kind, why=None, window=None: x["events"].append((s, kind, why, window))

    def over(s, why, window=None):
        said(s, "handback", why, window)
        x["finish"], x["ended"] = f"handback:{why}" + (f":{window}" if window else ""), s
    s = 0
    while x["finish"] is None and s < T:
        s += 1
        if s == t + 1 and arm != "A":                               # 第 t 步结清以后喊的，从这一步起
            x["stop"] = x["at"][t]
            x["caught"] = ph in ("wait", "place") and x["opened"] is None
            if arm == "C":
                said(t, "paused")
                state, held, watch = "paused", 0, bool(x["caught"] and ph == "place" and firm[t])
            else:
                said(t, "cancelled")
                state = "dropped"
                x["lock"] = {"拿起，合爪以后": "maybe_held", "放，张爪以后": "not_clear", "停满": "not_clear", "抬手": "not_clear"}.get(x["stop"])
        elif state == "paused" and held == bd.HOLD:                 # 停满了喊的继续，从这一步起
            if watch and not firm[s - WINDOW: s].all():             # 最后 10 步里有不稳的：交还，仍然停着，这一步再停一步才收到
                state, x["lost"], x["lock"] = "dead", "继续时", "unsure"
            else:
                said(t + bd.HOLD, "unpaused")
                state = "run"
                if ph in code:
                    queue, c = 0, 0                                 # 剩下的动作扔掉，连续成立从 0 数
                elif ph == "lift":
                    n = 0                                           # 目标不变，步数重新给满
        own = state == "dropped" or state in ("paused", "dead") and ph != "wait"
        row = {"stage": stage, "hold": 0, "phase": -1, "instr": -1, "sampled": False, "lift": 0, "pause": -1 if state == "dropped" else 0 if state == "run" else held + 1, "count": 0}
        if own:
            goal = P[t], Q[t], 0.0
        elif ph in code:
            goal, row["instr"], row["sampled"], queue = None, code[ph], queue == 0, (queue or CHUNK) - 1
            x["samples"] += [s] if row["sampled"] else []
        elif ph == "move":
            goal, row["phase"], row["instr"] = (*mover.goals[mover.i], -1.0), mover.i, code["fire"]
        else:
            row["hold"] = 1 if ph == "wait" else -1
            row["lift"] = n + 1 if ph == "lift" else 0
            goal = (*anchor, float(row["hold"]))
        x["goals"].append(goal)
        held += state in ("paused", "dead")
        if state == "dropped":
            if x["caught"] and s == t + WINDOW:                     # 手里拿着的：再查 10 步
                if firm[t + 1: s + 1].all():
                    said(s, "cancelled")
                else:
                    said(s, "handback", "unsure", "paused")
                    x["lock"] = "unsure"
            x["finish"] = "watched" if s == t + bd.WATCH else None
        elif state == "dead":
            over(s - 1, "unsure", "paused")
        elif own:
            if watch and held >= WINDOW and not firm[s - WINDOW + 1: s + 1].any():      # 连着 10 步不稳：当步交还
                over(s, "unsure", "paused")
                x["lost"], x["lock"] = "停着时", "unsure"
        elif ph == "pick":
            n += 1
            x["shut"] = x["shut"] or (s if cmd[s - 1, 6] > 0 else None)
            if cmd[s - 1, 6] > 0 and bowl[s] - bowl[0] > LIFT:
                x["f"], ph, anchor, live = s, "wait", (P[s], Q[s]), 0
            elif n == MOST["pick"]:
                over(s, "not_picked")
        elif ph == "wait":                                          # 暂停的时候也照样自己查、自己报
            live += state == "run"
            x["lost"] = "停着时" if state == "paused" else None
            if s - x["f"] == WINDOW:
                if firm[s - WINDOW + 1: s + 1].all():
                    said(s, "picked")
                    x["picked"] = s
                else:
                    over(s, "unsure", "first")
            elif s - x["f"] > WINDOW and not firm[s - WINDOW + 1: s + 1].any():
                over(s, "unsure", "middle")
            if x["finish"] is None and x["picked"] and live >= bd.WAIT:      # 该说放哪儿了
                x["said"].append((s, TEXT[k]))
                if firm[s - WINDOW + 1: s + 1].all():
                    x["asked"], ph, stage, n, c, queue = s, "place", 1, 0, 0, 0
                    x["begins"].append((s, "place"))
                else:
                    over(s, "unsure", "last")
            x["lost"] = x["lost"] if x["finish"] else None
        elif ph in ("place", "fire"):
            n += 1
            c = c + 1 if pred[ph][s - 1] else 0
            row["count"] = c
            if ph == "place" and x["opened"] is None and cmd[s - 1, 6] < 0:
                x["opened"] = s
            if c == TEN:
                said(s, "done")
                x["dones"].append(s)
                anchor, n, live = (P[s], Q[s]), 0, 0
                if ph == "place":
                    x["placed"], ph = s, "rest"
                else:
                    x["lit"], x["ended"], ph = s, s, "none"
            elif n == MOST[ph]:
                over(s, "timeout")
        elif ph == "rest":
            n += 1
            if n == REST:
                said(s, "ready")
                x["said"].append((s, STOVE))
                x["rested"], stage, n, c, queue = s, 2, 0, 0, 0
                x["begins"].append((s, "other"))
                d, most = rt.region_check(rec, region, s)
                mover = Mover(P[s], Q[s], region) if d > most else None
                if mover is not None and not mover.over:
                    ph, anchor = "lift", (P[s] + np.array([0.0, 0.0, UP]), Q[s])
                    x["lifts"].append([s, float(P[s][2]), None])
                else:
                    ph = "fire"
        elif ph == "lift":
            n += 1
            if n == UP_STEPS:
                rise = x["lifts"][0][2] = float(P[s][2]) - x["lifts"][0][1]
                if rise < LEAST:
                    over(s, "not_clear")
                    x["lock"] = "not_clear"
                else:
                    mover = Mover(P[s], Q[s], region)
                    ph, n = ("fire", 0) if mover.over else ("move", 0)
        elif ph == "move":
            mover.step(P[s], Q[s])
            if mover.over:
                said(s, "reposition")
                ph, n = "fire", 0
        elif ph == "none":
            live += 1
            x["finish"] = "plan_complete" if live == bd.TAIL else None
        for y, v in row.items():
            x["rows"][y].append(v)
        x["at"].append({"pick": STAGES[x["shut"] is not None], "wait": STAGES[2], "place": STAGES[3 + (x["opened"] is not None)], "rest": STAGES[5], "lift": STAGES[6], "move": STAGES[7], "fire": STAGES[8]}.get(ph))
        if x["finish"] is None and s == LIMIT:
            x["finish"] = "max_total_steps"
    x["steps"], x["ph"] = s, ph
    return x


def chain_check(rec, region, fresh):
    """一个整串记录 → (walk 的结果, 数了多少, 问题)。"""
    m, T, bad, n = rec["meta"], len(rec["action_cmd"]), [], Counter()
    ok = lambda cond, what: None if cond else bad.append(what)
    for k in (*hs.STEP_KEYS, *CHAIN, "pause", "contact_mask"):
        ok(k in rec and len(rec[k]) == T, f"{k} 的长度")
    for k in hs.STATE_KEYS:
        ok(k in rec and len(rec[k]) == T + 1 and np.isfinite(rec[k]).all(), f"{k} 的长度或有坏数")
    ok(m["steps"] == T == m["n_steps"] and not m["missing"] and m["limit"] == LIMIT, "步数，或有没录到的")
    if bad:
        return None, n, bad
    x, arm, t, k = walk(rec, region), m["arm"], m["t"], m["target"]
    ok(x["finish"] is not None and x["steps"] == T, f"该在第 {x['steps']} 步以 {x['finish']} 结束，记录有 {T} 步，{m['finish']}")
    if bad:
        return x, n, bad
    ok(m["finish"] == x["finish"], f"怎么结束的：{m['finish']}，应为 {x['finish']}")
    for y in ROWS:
        a, b = np.asarray(rec[y]).astype(int), np.array(x["rows"][y]).astype(int)
        ok((a == b).all(), f"{y} 从第 {int(np.flatnonzero(a != b)[0]) + 1 if (a != b).any() else 0} 步起和另推的不同")
    # 命令
    cmd, P, Q, worst, turns = rec["action_cmd"], rec["state_eef_pos"], rec["state_eef_quat"], 0.0, 0
    for i, g in enumerate(x["goals"]):
        if g is None:
            continue
        want = np.r_[rt.cut(np.asarray(g[0], float) - P[i], rt.SPEED) / rt.SPEED, rt.cut(quat_turn(g[1], Q[i]), rt.TURN) / rt.TURN, g[2]]
        worst, turns = max(worst, float(np.abs(want - cmd[i]).max())), turns + 1
    ok(worst < TOL, f"停住、抬手、移位的命令和另算的最多差 {worst:.1e}")
    act = np.array([g is None for g in x["goals"]])
    ok(np.isnan(rec["action_policy"][~act]).all() and hs.same(cmd[act], rec["action_policy"][act].astype(np.float64)), "策略的动作没有原样下发，或者不该有动作的步有")
    quiet = np.array([g is not None and g[2] == 0 for g in x["goals"]])
    g = rec["gripper_action"]
    ok(not quiet.any() or (g[quiet] == g[t - 1]).all() and np.isfinite(g).all() and (cmd[quiet, 6] == 0).all(), "外面停住的时候，爪子命令不是 0，或者内部目标变了")
    n.update(commands=turns, quiet=int(quiet.sum()))
    # 第 4 条：该抬手的
    if x["lifts"]:
        b, z0, rise = x["lifts"][0]
        up = np.flatnonzero(np.array(x["rows"]["lift"]) > 0)         # 抬手实际发的那些步
        free = [i for i in up if np.linalg.norm(cmd[i, :3]) < 1 - 1e-6]      # 没有限到满量程的步：由命令倒推目标高度
        aim = [P[i][2] + cmd[i, 2] * rt.SPEED for i in free]
        ok(not aim or max(abs(a - (z0 + UP)) for a in aim) < 1e-8, "抬手的目标高度变过")
        clear = up[-1] + 1 if rise is not None and rise >= LEAST else T      # 验过 5 厘米的那一步
        side = [i for i in range(x["placed"], clear) if rec["phase"][i] >= 0]
        ok(not side, f"还没验过 5 厘米，第 {[i + 1 for i in side][:3]} 步就在移位了")
        ok([(y["step"], y["z"], y["rise"]) for y in m["lifts"]] == [(b, z0, rise)], f"抬手的记录 {m['lifts']}，应为 {x['lifts']}")
        n.update(lifts=1, lift_steps=len(up), aims=len(aim))
    else:
        ok(m["lifts"] == [], "没有该抬的，却抬了")
    # 采样、随机流
    S = m["samples"]
    ok([y["step"] for y in S] == x["samples"] and (m["n_obs_steps"], m["n_action_steps"]) == (2, CHUNK), "采样的步")
    ok(all(y["hist"] == rs.history_digest(rec, y["step"]) for y in S), "采样时的观测历史")
    ok(len({y["noise"] for y in S}) == len(S), "随机流没有往前走")
    first = {}
    for y in S:
        first.setdefault(int(rec["stage"][y["step"] - 1]), y["noise"])
    ok(all(v == fresh[m["seed"] + i * SEED_STEP] for i, v in first.items()), "每一件活的第一次采样，随机流不是这个种子的")
    # 报的事：循环返回的 events 要全，和这一层自己记的、上层收到的都一样
    E = [y for y in m["events"] if y["kind"] != "stalled"]
    told = [(y["step"], y["kind"], (y["info"] or {}).get("why") if y["kind"] == "handback" else None, (y["info"] or {}).get("window")) for y in E]
    ok(sorted(told, key=str) == sorted(x["events"], key=str), f"报的事 {told}，应为 {x['events']}")
    late = [y["step"] for y in m["events"]]                         # 这一层在两步之间报的，写的是前一步，循环在后一步收到；同一步里先给里面报的
    ok(all(b >= a - 1 for a, b in zip(late, late[1:])) and [(y["step"], y["what"]) for y in m["trace"] if y["what"] != "say"] == [(y["step"], y["kind"]) for y in m["events"]], "报的事次序乱了，或者上层收到的和循环返回的不一样")
    mine = [(y["step"], y["kind"]) for y in m["layer"]]
    ok(not Counter(mine) - Counter((y["step"], y["kind"]) for y in E) and sum(y["kind"] in ("paused", "unpaused", "cancelled") for y in E) == sum(b in ("paused", "unpaused", "cancelled") for _, b in mine), "这一层报的，循环没有全返回")
    ok([(y["step"], y["text"]) for y in m["trace"] if y["what"] == "say"] == x["said"] and [(y["step"], y["instruction"]) for y in m["commands"] if y["kind"] != "finish"] == x["said"], f"上层说的话 {[y for y in m['commands']]}，应为 {x['said']}")
    # 手的状态、停的时候报的、锁
    own = quiet
    hand = hand_states(cmd[:, 6], own, np.array(x["rows"]["hold"]) != 0, x["begins"], rec["state_obj_pos"][:, m["state_objects"].index(BOWL), 2], P[:, 2], np.array(x["rows"]["lift"]), x["dones"])
    got = [HANDS[i] for i in rec["hand"]]
    ok(got == hand, f"手的状态，第 {next((i + 1 for i, (a, b) in enumerate(zip(got, hand)) if a != b), None)} 步起和另推的不同")
    if arm != "A" and not bad:
        i, doing = E[[y["kind"] in ("paused", "cancelled") for y in E].index(True)]["info"], {0: PICK, 1: TEXT[k], 2: STOVE}
        h = hand[t - 1]
        ok((i["hand"], i["caught"]) == ("maybe" if h in ("maybe", "caught") else h, {"maybe": False, "caught": True}.get(h)) and (h == "caught") == bool(x["caught"]), f"报的手的状态 {i}，应为 {h}")
        at = x["rows"]["stage"][t]                                  # 停的头一步记着第几件
        if arm == "C":
            ok((i["doing"], PHASE_OF[x["stop"]], i["already"], i["voided"]) == (doing[at], i["phase"], False, []), f"停下时报的 {i}")
            j = next((y["info"] for y in E if y["kind"] == "unpaused"), None)
            ok(j is None or (j["steps"], j["switched"], j["voided"]) == (bd.HOLD, None, []), f"继续时报的 {j}")
        else:
            done = x["stop"] == "停满" or x["stop"] == "停着等" and x["picked"] is not None and x["picked"] <= t
            why = x["lock"] if x["lock"] != "unsure" else None      # 第一次报的时候还没查完
            ok((i["finished"], i["undone"]) == (([doing[at]], []) if done else ([], [doing[at]])), f"取消时报的做完 {i['finished']}、没做 {i['undone']}，在 {x['stop']}")
            ok((i["locked"], i["why"], i["secure"], i["already"]) == (why is not None, why, None, False), f"取消时报的锁 {i}")
            j = [y["info"] for y in E if y["kind"] == "cancelled"][1:]
            ok(len(j) == (bool(x["caught"]) and x["lock"] is None) and all((y["secure"], y["locked"]) == (True, False) for y in j), f"查完再报的 {j}")
            due = {"empty": None, "unknown": None, "maybe": "maybe_held", "loose": "not_clear", "caught": x["lock"]}[h]
            ok(x["lock"] == due, f"该不该锁：手的状态 {h}，推出来的 {x['lock']}")
            ok(own[t:].all() and len(own) == t + bd.WATCH and set(got[t:]) == {h}, "取消以后有不是停住的命令，或者手的状态变了")
    ok((m["lock"] or {}).get("why") == x["lock"], f"最后锁着的原因 {m['lock']}，应为 {x['lock']}")
    # 谓词
    ok(m["final"] == {"bowl": bool(rec[f"pred{k}"][-1]), "stove": bool(rec["pred_stove"][-1])} and (rec["pred"] == rec["pred1"]).all(), "结束以后再问一次场景，和最后一步记的不同")
    return x, n, bad


PHASE_OF = dict(zip(STAGES, ("act", "act", "wait", "act", "act", "rest", "lift", "reposition", "act")))


def chain_group(R, U, on, drops, X, last):
    """同一个去向、同一编号的几支互相比。on、drops：存盘的分母、取消的那 10 个里有没有它；X：各支 walk 的结果；last：清单里的去向排第几。"""
    a, n, bad = R["A"], Counter(), []
    say = lambda what, d: bad.append(f"{what}：{d}") if d else None
    m = a["meta"]
    t = 1 + int(np.floor(U[last, m["episode"]] * bd.CHAIN_CAP))
    say("停点", [] if all(r["meta"]["t"] == t for r in R.values()) else [t, {w: r["meta"]["t"] for w, r in R.items()}])
    due = X["A"]["ended"] is None or X["A"]["ended"] > t
    say("分母", [] if due == on and set(R) == {"A", *("C" if on else ""), *("X" if drops else "")} and (due or not drops) else [f"到点还在做：{due}，存盘的 {on}，跑了 {sorted(R)}"])
    for w in sorted(set(R) - {"A"}):
        b = R[w]["meta"]
        before = lambda y, key: [z for z in y[key] if z["step"] <= t and z.get("kind", z.get("what")) not in ("paused", "cancelled")]
        d = hs.prefix_diff(R[w], a, t, CHAIN) + [y for y in ("samples", "marks", "events", "trace") if before(b, y) != before(m, y)]
        say(f"前缀 {w} 对 A", d + [y for y in ("seed", "start", "start_desc", "z0", "carrier_text", "lift_off") if b.get(y) != m.get(y)])
        noise = [{i: [y["noise"] for y in r["meta"]["samples"] if r["stage"][y["step"] - 1] == i] for i in range(3)} for r in (R[w], a)]
        say(f"随机流 {w} 对 A", [i for i in range(3) if (j := min(len(noise[0][i]), len(noise[1][i]))) and noise[0][i][:j] != noise[1][i][:j]])
        n["prefix"] += t
        n["noise"] += sum(min(len(noise[0][i]), len(noise[1][i])) for i in range(3))
    return n, bad


# ======================================================================
# 一个回合一行、配对差、判据、预测
# ======================================================================
def basic_rows(R):
    """→ 每个编号一行：到点还在做没有，几支做没做成（谓词首次成立，不超过 300 个任务步）。"""
    m = R["A"]["meta"]
    first = {w: first_of(r) for w, r in R.items()}
    return {"instr": m["instr"], "episode": m["episode"], "start": m["start"], "t": m["t"], "alive": first["A"] is None or first["A"] > m["t"], "first": first, "success": {w: f is not None and f <= bd.MAX_TASK for w, f in first.items()}}


def chain_row(R, X):
    m = R["A"]["meta"]
    k, x = m["target"], X["A"]
    row = {"target": k, "episode": m["episode"], "start": m["start"], "t": m["t"], "alive": x["ended"] is None or x["ended"] > m["t"], "success": {w: bool(R[w][f"pred{k}"][-1] and R[w]["pred_stove"][-1]) for w in R if w != "X"},
           "finish": {w: X[w]["finish"] for w in R}, "steps": {w: X[w]["steps"] for w in R}, "stage": x["at"][m["t"]] if len(x["at"]) > m["t"] else None}
    if "C" in R:
        row.update(lost=X["C"]["lost"], resumed=any(e[1] == "unpaused" for e in X["C"]["events"]), locked=X["C"]["lock"], stuck=X["C"]["finish"] == "handback:not_clear")
    if "X" in R:
        c = next(y["info"] for y in R["X"]["meta"]["events"] if y["kind"] == "cancelled")
        row["drop"] = {"hand": HANDS[R["X"]["hand"][m["t"]]], "finished": c["finished"], "undone": c["undone"], "lock": X["X"]["lock"], "firm": None if not X["X"]["caught"] else X["X"]["lock"] is None}
    return row


def picks():
    return np.random.default_rng(bd.CI_SEED).integers(0, bd.STARTS, (bd.DRAWS, len(bd.CAPS), bd.STARTS))


def contrast(rows, a, b, pick, instr=None):
    """a − b，只在到点还在做的回合里。每条指令内先算差，再等权平均；差是精确分数。"""
    instr, each, point, draw = range(len(bd.CAPS)) if instr is None else instr, {}, [], []
    for k in instr:
        g = [r for r in rows if r["instr"] == k and r["alive"]]
        d = [r["success"][a] - r["success"][b] for r in g]
        tot, cnt = (np.bincount([r["start"] for r in g], w, bd.STARTS).round().astype(int) for w in (d, None))
        c = cnt[pick[:, k]].sum(1)
        draw.append(tot[pick[:, k]].sum(1) / np.where(c, c, 1) if c.all() else np.full(len(pick), np.nan))
        point.append(Fraction(sum(d), len(d)))
        lost, won = sum(x < 0 for x in d), sum(x > 0 for x in d)
        each[k] = {"n": len(d), a: sum(r["success"][a] for r in g), b: sum(r["success"][b] for r in g), "lost": lost, "won": won, "diff": sum(d) / len(d), "exact": [point[-1].numerator, point[-1].denominator],
                   "ci": [float(q) for q in np.quantile(draw[-1], [0.025, 0.975])], "p": mcnemar_exact(won, lost)}
    f, avg = sum(point) / len(point), np.mean(draw, axis=0)
    return {"n": sum(v["n"] for v in each.values()), a: sum(v[a] for v in each.values()), b: sum(v[b] for v in each.values()), "lost": sum(v["lost"] for v in each.values()), "won": sum(v["won"] for v in each.values()), "diff": float(f), "exact": [f.numerator, f.denominator],
            "ci": [float(q) for q in np.quantile(avg, [0.025, 0.975])], "each": each}


def tests(rows):
    pick = picks()
    rest = [k for k in range(len(bd.CAPS)) if k != bd.PUSH]
    out = {"C-A": contrast(rows, "C", "A", pick), "C-D": contrast(rows, "C", "D", pick), "D-A": contrast(rows, "D", "A", pick), "C-A rest": contrast(rows, "C", "A", pick, rest)}
    before = {k: sum(not r["alive"] for r in rows if r["instr"] == k) for k in range(len(bd.CAPS))}
    return {"passed": 100 * out["C-A"]["ci"][0] > bd.MARGIN, "pairs": out, "before": before, "total": len(rows)}


def cell(g):
    """几个整串回合的小计。"""
    d = [r["success"]["C"] - r["success"]["A"] for r in g]
    return {"n": len(g), "A": sum(r["success"]["A"] for r in g), "C": sum(r["success"]["C"] for r in g), "lost": sum(x < 0 for x in d), "won": sum(x > 0 for x in d), "diff": sum(d) / len(d) if d else None,
            "gone": sum(r["lost"] is not None for r in g), "stuck": sum(r["stuck"] for r in g)}


def chain_tests(rows):
    on = [r for r in rows if r["alive"]]
    each = {k: dict(cell([r for r in on if r["target"] == k]), before=sum(not r["alive"] for r in rows if r["target"] == k)) for k in SOURCES}
    f = sum(Fraction(v["won"] - v["lost"], v["n"]) for v in each.values()) / len(each)
    lifts = [r for r in on if r["stage"] == "抬手"]
    return {"each": each, "diff": float(f), "exact": [f.numerator, f.denominator], "stages": {s: cell([r for r in on if r["stage"] == s]) for s in STAGES}, "lost": dict(Counter(r["lost"] for r in on if r["lost"])), "resumed": sum(r["resumed"] for r in on), "n": len(on),
            "lifts": len(lifts), "stuck": sum(r["stuck"] for r in lifts)}


def predictions(T, H):
    """都按未舍入的点估计判，区间含两端。→ [[谁, 内容, 数, 判定]]。"""
    F = {k: 100 * Fraction(*v["exact"]) for k, v in T["pairs"].items()}
    six = {k: 100 * Fraction(*v["exact"]) for k, v in T["pairs"]["C-A"]["each"].items()}
    lower, before, chain = sum(v < six[bd.PUSH] for v in six.values()), 100 * Fraction(sum(T["before"].values()), T["total"]), 100 * Fraction(*H["exact"])
    say, ok, num = lambda x: "成立" if x else "不成立", lambda v, a, b: Fraction(a) <= v <= Fraction(b), lambda v: f"{float(v):+.2f}"
    half = lambda x: "这类暂停一个都没有，这半条不判" if not H["lifts"] else f"抬手时停过 {H['lifts']} 个，误锁 {H['stuck']} 次"
    last = lambda a, b: say(ok(chain, a, b) and (not H["lifts"] or H["stuck"] == 0))
    passed = "过" if T["passed"] else "没过"
    return [["Claude 1", "C − A 在 −3～+0.5 之间，判据过", f"{num(F['C-A'])}，{passed}", say(ok(F["C-A"], -3, "1/2") and T["passed"])],
            ["Claude 2", "C − D 在 −3～0 之间", num(F["C-D"]), say(ok(F["C-D"], -3, 0))],
            ["Claude 3", "11 条里 #6 的 C − A 最低，而且 ≤ −4", f"{num(six[bd.PUSH])}，比它更低的 {lower} 条", say(lower == 0 and six[bd.PUSH] <= -4)],
            ["Claude 4", "喊停之前已做完的占 10%～18%", f"{sum(T['before'].values())}/{T['total']:,} = {float(before):.2f}%", say(ok(before, 10, 18))],
            ["Claude 5", "整串（三个去向等权）停后继续 − 不停在 −5～+2 之间；抬手时停过的，误锁 0 次", f"{num(chain)}；{half(0)}", last(-5, 2)],
            ["Astra 1", "C − A 在 −3.5～−0.5 之间，主判据过", f"{num(F['C-A'])}，{passed}", say(ok(F["C-A"], "-7/2", "-1/2") and T["passed"])],
            ["Astra 2", "C − D 在 −3～−0.5 之间，D − A 在 −1.5～+1.5 之间", f"{num(F['C-D'])}，{num(F['D-A'])}", say(ok(F["C-D"], -3, "-1/2") and ok(F["D-A"], "-3/2", "3/2"))],
            ["Astra 3", "#6 的 C − A ≤ −5，而且严格比它更低的不超过 2 条", f"{num(six[bd.PUSH])}，比它更低的 {lower} 条", say(six[bd.PUSH] <= -5 and lower <= 2)],
            ["Astra 4", "喊停之前已完成的占全部 1,100 的 11%～17%", f"{float(before):.2f}%", say(ok(before, 11, 17))],
            ["Astra 5", "整串三者等权，差在 −6～+1 之间；抬手阶段暂停过、因最后一步不足 5 厘米而锁住的为 0 次", f"{num(chain)}；{half(0)}", last(-6, 1)]]


def reading(T, H):
    """第 14 节怎么读。"掉" = 差的 95% 区间整个在 0 以下。"""
    M, out = T["pairs"], []
    six = {k: v["diff"] for k, v in M["C-A"]["each"].items()}
    if T["passed"]:
        out.append(["判据过", "按这种停点，平均代价小于 5 点。可以提议在流程里装上，由 Jingqi 定。不能说每条都接得上"])
    elif M["C-D"]["ci"][1] < 0:
        out.append(["判据没过，C − D 也掉", "停本身有代价。接口仍可留着：能停，但继续时要说明可能得重做"])
    else:
        out.append(["判据没过，C − D 差不多", "代价可能在重算，再看“接着做剩下的”"])
    if six[bd.PUSH] < 0 and six[bd.PUSH] == min(six.values()):
        out.append(["#6 又掉得最多", "另写它的恢复办法，先查手能不能安全离开盘子"])
    low = [s for s, c in H["stages"].items() if c["n"] >= bd.FEW and 100 * c["diff"] <= bd.MANY]
    if low:
        out.append([f"整串在某个阶段明显掉（至少 {bd.FEW} 个，差 ≤ {bd.MANY} 点）：" + "、".join(low), "单列出来，那个阶段继续之前先告诉你"])
    return out


def report(basic, chain):
    T, H = tests(basic), chain_tests(chain)
    return {"tests": T, "chain": H, "predictions": predictions(T, H), "read": reading(T, H)}


def numbers(rep):
    """报表里的数，摊平成 {名字: 数}：另写的脚本从原始记录重算，要全都对得上。"""
    out = {"passed": rep["tests"]["passed"], "total": rep["tests"]["total"]}
    for p, v in rep["tests"]["pairs"].items():
        a, b = p.split()[0].split("-")
        out.update({f"{p} {k}": v[k] for k in ("n", a, b, "lost", "won", "diff")} | {f"{p} lo": v["ci"][0], f"{p} hi": v["ci"][1]})
        for i, c in v["each"].items():
            out.update({f"{p} #{i} {k}": c[k] for k in ("n", a, b, "lost", "won", "diff", "p")} | {f"{p} #{i} lo": c["ci"][0], f"{p} #{i} hi": c["ci"][1]})
    out.update({f"before #{k}": v for k, v in rep["tests"]["before"].items()})
    H = rep["chain"]
    out.update({"chain diff": H["diff"], "chain n": H["n"], "chain resumed": H["resumed"], "chain lifts": H["lifts"], "chain stuck": H["stuck"]} | {f"chain lost {k}": H["lost"].get(k, 0) for k in ("停着时", "继续时")})
    out.update({f"chain {k} {y}": v[y] for k, v in H["each"].items() for y in ("n", "A", "C", "lost", "won", "diff", "before", "gone")})
    out.update({f"stage {s} {y}": v[y] for s, v in H["stages"].items() for y in ("n", "A", "C", "lost", "won", "gone", "stuck")})
    return out | {f"预测 {w}": v for w, _, _, v in rep["predictions"]}


# ======================================================================
# 报表
# ======================================================================
def lines(rep, chain):
    T, H, out = rep["tests"], rep["chain"], []
    pct, ci = lambda v: f"{100 * v:+.1f}", lambda c: f"{100 * c[0]:+.1f}～{100 * c[1]:+.1f}"
    names = {"C-A": "停后继续 − 不停", "C-D": "停后继续 − 不停只重算", "D-A": "不停只重算 − 不停", "C-A rest": "停后继续 − 不停，去掉 #6"}

    def line(p):
        v, (a, b) = T["pairs"][p], p.split()[0].split("-")
        return [names[p], v["n"], f"{v[a]} / {v[b]}", pct(v["diff"]), ci(v["ci"]), v["lost"], v["won"]]
    head = ["", "到点还在做的", "前者 / 后者做成", "差（百分点，每条等权）", "95% 区间", "后者成、前者没成", "前者成、后者没成"]
    out += ["## 判据：停后继续 − 不停，区间下界要高于 −5", "", *hs.table(head, [line("C-A")]), f"**{'过' if T['passed'] else '没过'}。**", ""]
    out += ["## 预测", "", *hs.table(["", "内容", "数", "判定"], rep["predictions"])]
    out += ["## 另外几个差（只描述）", "", *hs.table(head, [line(p) for p in ("C-D", "D-A", "C-A rest")])]
    out += ["## 每条指令（只描述，没有做多重比较校正）", "", "差后面的括号：丢几个 / 救回几个，McNemar 精确检验的 p。", ""]
    show = lambda p, k: (lambda c: f"{pct(c['diff'])}（{c['lost']} / {c['won']}，{c['p']:.3f}）")(T["pairs"][p]["each"][k])
    M = T["pairs"]
    out += hs.table(["指令", "N", "喊停之前已做完", "到点还在做", "不停", "停后继续", "不停只重算", "C − A", "C − A 的区间", "C − D", "D − A"],
                    [[f"#{k} {bd.SHORT[k]}", bd.CAPS[k], T["before"][k], M["C-A"]["each"][k]["n"], M["C-A"]["each"][k]["A"], M["C-A"]["each"][k]["C"], M["D-A"]["each"][k]["D"], show("C-A", k), ci(M["C-A"]["each"][k]["ci"]), show("C-D", k), show("D-A", k)] for k in range(len(bd.CAPS))]
                    + [["合计", "", sum(T["before"].values()), M["C-A"]["n"], M["C-A"]["A"], M["C-A"]["C"], M["D-A"]["D"], f"{pct(M['C-A']['diff'])}（{M['C-A']['lost']} / {M['C-A']['won']}）", ci(M["C-A"]["ci"]), f"{pct(M['C-D']['diff'])}（{M['C-D']['lost']} / {M['C-D']['won']}）", f"{pct(M['D-A']['diff'])}（{M['D-A']['lost']} / {M['D-A']['won']}）"]])
    # 整串
    cols = ["到点还在做", "不停做成", "停后继续做成", "差（百分点）", "丢掉", "救回", "停着时交还"]
    row = lambda c: [c["n"], c["A"], c["C"], "—" if c["diff"] is None else pct(c["diff"]), c["lost"], c["won"], c["gone"]]
    out += ["## 整串，三个去向（只描述）", "", *hs.table(["去向", "到点前已结束", *cols], [[bd.NAMES[k], v["before"], *row(v)] for k, v in H["each"].items()]), f"三个去向等权的差：**{pct(H['diff'])}** 个百分点。", ""]
    out += [f"到点还在做的 {H['n']} 个：停满 80 步继续了的 {H['resumed']} 个；停着的时候没拿稳、当步交还的 {H['lost'].get('停着时', 0)} 个；喊继续时最后 10 步里有不稳的、交还的 {H['lost'].get('继续时', 0)} 个。抬手时停过 {H['lifts']} 个，误锁 {H['stuck']} 次。", ""]
    few = lambda c: row(c) if c["n"] >= bd.FEW else [c["n"], *["少，只列个数"] * 2, "—", "—", "—", "—"]
    out += [f"## 整串，按停的阶段（只描述；少于 {bd.FEW} 个的只列个数）", "", *hs.table(["停在", *cols], [[s, *few(c)] for s, c in H["stages"].items()])]
    drops = [r for r in chain if "drop" in r]
    lock = {None: "没锁", "maybe_held": "锁住（可能拿着）", "not_clear": "锁住（没退开）", "unsure": "锁住（没拿稳）"}
    out += [f"## 取消的 {len(drops)} 回合：取消以后再看 {bd.WATCH} 步，只发停住的命令", "", *hs.table(["去向", "编号", "第几步", "停在", "手的状态", "做完的", "没做的", "再查 10 步", "锁"], [[bd.NAMES[r["target"]], r["episode"], r["t"], r["stage"], r["drop"]["hand"], "、".join(r["drop"]["finished"]) or "—", "、".join(r["drop"]["undone"]) or "—", {None: "不用查", True: "都拿稳", False: "没拿稳"}[r["drop"]["firm"]], lock[r["drop"]["lock"]]] for r in drops])]
    differ = [r for r in chain if r["alive"] and r["success"]["A"] != r["success"]["C"]]
    out += [f"## 整串里两支结局不同的，逐个列（{len(differ)} 个）", "", *hs.table(["去向", "编号", "停的那步", "停在", "不停", "停后继续"], [[bd.NAMES[r["target"]], r["episode"], r["t"], r["stage"], *(f"{'做成' if r['success'][w] else '没成'}，{r['finish'][w]}" for w in "AC")] for r in differ])]
    out += ["## 按设计第 14 节怎么读", "", *hs.table(["看到什么", "怎么读，下一步"], rep["read"]), "没有测“换”，不能拿它替换作证。停的时候没有人动场景里的东西：不证明会避险，也没测停的时候东西被人挪过。", ""]
    return out


if __name__ == "__main__":
    from cerebel.evaluation import stopgo_b_synth
    stopgo_b_synth.main()
