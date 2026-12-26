"""随时停、随时续 · 主实验的核对和评分（设计见 docs/gen2/pause.md 第 5～7 节）。只用 numpy，离线读逐步记录，不导入中间层。

时间：记录的第 i 行（从 0 数）是第 i+1 个环境步，State 的第 i 行是第 i 步执行之后。第 t 步 = 停之前的最后一个任务步；停的是第 t+1 … t+80 个环境步。
self_check   一个记录自己前后对不对得上：停、任务步、谓词、计数、首次成立、收尾、采样时刻、历史摘要、夹爪，全从逐步的数组重算
hold_gap     停住的命令从 State 另算（旋转用自己写的四元数算式），返回与实发命令的最大差
group_check  同编号四支：到 t 逐位相同；B、C 停的整段相同；停点；t 在一块末尾时整条相同；随机流；B 剩下的动作
row_of       一个记录一行；stop_of 停的那一段（B、C 相同，只算一份）
contrast     两支之差：每条指令内按起点整簇重抽，11 条等权，10,000 次，四支、各个差共用同一批抽样
"""
from fractions import Fraction

import numpy as np

from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pause_design as pd
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation import retreat_stats as rt
from cerebel.evaluation.follow import mcnemar_exact, signflip_exact
from cerebel.evaluation.pickwait_stats import quat_turn

EXTRA = ("held", "task", "own", "count", "sampled")
SPEED, TURN, DT, TOL = 0.05, 0.5, 0.05, 1e-9                        # 每步最多平移（米）、转（弧度）；一步几秒
STILL = 0.01                                                        # 手心慢于多少米/秒算静下来
HAND = ("gripper0", "robot0_right_hand")
LEFT, RIGHT = ("gripper0_leftfinger", "gripper0_finger_joint1_tip"), ("gripper0_rightfinger", "gripper0_finger_joint2_tip")
ROBOT = ("robot0", "gripper0", "mount0")
CLASSES = ("张着没碰", "张着碰着", "合着碰着", "合着没碰", "正在开合")
END = ("停末不成立", "停末成立，续做第一步还成立", "停末成立，续做第一步变假，后来救回", "停末成立，续做第一步变假，没救回")


# ======================================================================
# 核对
# ======================================================================
def self_check(rec):
    """→ 问题列表。"""
    m, bad, T = rec["meta"], [], len(rec["action_cmd"])
    ok = lambda cond, what: None if cond else bad.append(what)
    arm, t, n = m["arm"], m["t"], rec["held"]
    for k in (*hs.STEP_KEYS, *EXTRA, "contact_mask", *rt.ARM_KEYS):
        ok(k in rec and len(rec[k]) == T, f"{k} 的长度")
    for k in hs.STATE_KEYS:
        ok(k in rec and len(rec[k]) == T + 1 and np.isfinite(rec[k]).all(), f"{k} 的长度或有坏数")
    ok(m["steps"] == T == m["n_steps"] and not m["missing"], "步数，或有没录到的")
    if bad or t is not None and T <= t:
        return bad or ["还没到停点就收尾了"]
    # 停、任务步
    want = np.zeros(T, int)
    if arm in pd.PAUSED:
        want[t:t + pd.HOLD] = np.arange(1, pd.HOLD + 1)[:max(0, T - t)]
        ok(T > t + pd.HOLD, "停满以后没有续做")
    ok((n == want).all(), "停的那 80 步的位置")
    act, task = n == 0, np.cumsum(n == 0)
    ok((rec["task"] == task).all() and m["task_steps"] == int(task[-1]), "任务步数")
    # 谓词、计数、首次成立、收尾
    own, c, count = rec["own"], 0, []
    ok(((own == -1) == ~act).all() and not rec["pred"][~act].any(), "停着的时候读了谓词")
    for a, v in zip(act, own):
        c = c if not a else c + 1 if v == 1 else 0
        count.append(c)
    count = np.array(count)
    ok((rec["count"] == count).all(), "连续成立的计数")
    hit = np.flatnonzero(own == 1)
    first = int(task[hit[0]]) if len(hit) else None
    ok(m["first"] == first and m["success"] == (first is not None), "首次成立的步")
    stop = np.flatnonzero((count >= pd.DONE_HOLD) | (task >= pd.MAX_TASK) & act)
    ok(len(stop) and stop[0] == T - 1, "收尾的步")
    ok(m["finish"] == ("done" if count[-1] >= pd.DONE_HOLD else "timeout") and m["ten"] == (count[-1] >= pd.DONE_HOLD), "收尾的原因")
    ok(t is None if arm == "A" else first is None or t < first, "停点在首次成立之后")
    ok(m["end_pred"] in ((True, False) if arm in pd.PAUSED else (None,)), "停末的谓词")
    ok(m["goal_true_at_start"] is False and m["unavailable"] == [] and (m["instr"] in m["achieved"]) == m["success"], "起点已成立、有查不了的谓词，或首次成立时查的 11 条与自己的对不上")
    # 采样：队列空了才采，一块 8 个
    q, when, left = 0, [], None
    for i in range(T):
        if act[i]:
            when += [i] if q == 0 else []
            q = (q or pd.CHUNK) - 1
        if arm != "A" and i == t - 1:
            left, q = q, 0 if arm in pd.FRESH else q
    ok(np.flatnonzero(rec["sampled"]).tolist() == when and [x["step"] for x in m["samples"]] == [i + 1 for i in when] and [x["task"] for x in m["samples"]] == [int(task[i]) for i in when], "采样的步")
    ok(m["left"] == left and (left is None or left == pd.leftover(t)), "剩下几个动作")
    ok(all(x["hist"] == rs.history_digest(rec, x["step"]) for x in m["samples"]), "采样时的观测历史")
    ok(len({x["noise"] for x in m["samples"]}) == len(m["samples"]) and (m["n_obs_steps"], m["n_action_steps"]) == (2, pd.CHUNK), "随机流没有往前走，或观测、动作的步数变了")
    # 命令和夹爪
    ok(np.isnan(rec["action_policy"][~act]).all() and hs.same(rec["action_cmd"][act], rec["action_policy"][act].astype(np.float64)), "策略的动作没有原样下发")
    if arm in pd.PAUSED:
        g = rec["gripper_action"]
        ok((rec["action_cmd"][~act, 6] == 0).all(), "停着的时候夹爪命令不是 0")
        ok((g[t:t + pd.HOLD] == g[t - 1]).all() and np.isfinite(g).all(), "停着的时候夹爪的内部目标变了")
    return bad


def hold_gap(rec):
    """→ (停的步数, 命令与从 State 重算的最大差)。"""
    t = rec["meta"]["t"]
    P, Q, w = rec["state_eef_pos"], rec["state_eef_quat"], np.flatnonzero(rec["held"])
    want = np.array([np.r_[rt.cut(P[t] - P[i], SPEED) / SPEED, rt.cut(quat_turn(Q[t], Q[i]), TURN) / TURN, 0.0] for i in w]).reshape(-1, 7)
    return len(w), float(np.abs(want - rec["action_cmd"][w]).max(initial=0.0))


def prefix(a, b, n):
    """两个记录前 n 个环境步不同的项。"""
    return hs.prefix_diff(a, b, n, EXTRA) + rt.arm_prefix(a, b, n)


def whole(a, b):
    """整条逐位相同？"""
    x, y, n = a["meta"], b["meta"], len(a["action_cmd"])
    d = [] if n == len(b["action_cmd"]) else ["总步数"]
    d += prefix(a, b, min(n, len(b["action_cmd"])))
    return n, d + [k for k in ("first", "ten", "finish", "task_steps", "achieved", "unavailable", "samples", "control") if x[k] != y[k]]


def stop_again(rec, U):
    """从 A 的逐步谓词和重新生成的随机表算停点（另写的一份）。"""
    hit = np.flatnonzero(rec["own"] == 1)
    T = int(hit[0]) + 1 if len(hit) else pd.MAX_TASK
    return T, 1 + int(np.floor(U[rec["meta"]["instr"], rec["meta"]["episode"]] * (T - 1)))


def group_check(R, U):
    """同一条指令、同一编号的四支 {支: 记录} → (数了多少, 问题)。"""
    n, bad, t = {}, [], R["C"]["meta"]["t"]
    say = lambda what, d: bad.append(f"{what}：{d}") if d else None
    T, again = stop_again(R["A"], U)
    say("停点", [] if again == t and all(R[w]["meta"]["t"] == t for w in pd.ARMS[1:]) and 1 <= t < T else [again, t, T])
    for w in pd.ARMS[1:]:
        say(f"前缀 {w} 对 A", prefix(R[w], R["A"], t))
    say("停的整段 B 对 C", prefix(R["B"], R["C"], t + pd.HOLD) + ([] if R["B"]["meta"]["end_pred"] == R["C"]["meta"]["end_pred"] else ["停末的谓词"]))
    n["prefix_steps"], n["pause_steps"] = 3 * t, pd.HOLD
    if pd.leftover(t) == 0:
        for a, b in (("B", "C"), ("D", "A")):
            k, d = whole(R[a], R[b])
            say(f"没有剩下的动作 {a} 对 {b}", d)
            n["whole_steps"] = n.get("whole_steps", 0) + k
        n["no_left"] = 1
    noise = [[x["noise"] for x in R[w]["meta"]["samples"]] for w in pd.ARMS]
    k = min(map(len, noise))
    say("随机流", [] if all(x[:k] == noise[0][:k] for x in noise) else ["同一次采样的随机流不同"])
    n["noise"] = k
    k = min(pd.leftover(t), len(R["B"]["action_cmd"]) - t - pd.HOLD)
    a, b = R["A"]["action_policy"][t:t + k], R["B"]["action_policy"][t + pd.HOLD:t + pd.HOLD + k]
    say("B 剩下的动作", [] if hs.same(a, b) and not R["B"]["sampled"][t + pd.HOLD:t + pd.HOLD + k].any() else ["与 A 那一块不同"])
    n["left_actions"] = k
    return n, bad


# ======================================================================
# 一个回合一行
# ======================================================================
def mat(q):
    x, y, z, w = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1), np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def touching(rec, row):
    """第 row 行那 25 个子步里，手（手指、手掌）碰着的机器人以外的刚体 → {刚体名: {"左指", "右指", "手掌"}}。"""
    names, out = rec["cap_bodies"].tolist(), {}
    for a, b in rec["cap_contact_body"][rec["cap_contact_step"] == row]:
        for h, o in ((names[a], names[b]), (names[b], names[a])):
            if h.startswith(HAND) and not o.startswith(ROBOT):
                out.setdefault(o, set()).add("左指" if h in LEFT else "右指" if h in RIGHT else "手掌")
    return out


def class_of(rec, t):
    """停的那一刻属于哪一类 → (类, 是不是只碰着桌面)。开合看第 t 步之后夹爪的内部目标到没到头。"""
    g, hit = rec["gripper_action"][t - 1], touching(rec, t - 1)
    if not (np.abs(g) >= 1 - 1e-9).all():
        return "正在开合", False
    things = [b for b in hit if b != "table"]
    return ("合着" if g[0] < 0 else "张着") + ("碰着" if things else "没碰"), bool(hit) and not things


def moved(rec, name, a, b):
    """第 a 步之后到第 b 步之后，这个东西动了多少：物体是位置的差（米），抽屉、旋钮是关节的差（米或弧度）→ [b−a+1]，第 0 个是 0。"""
    if name in rec["meta"]["state_objects"]:
        p = rec["state_obj_pos"][a:b + 1, rec["meta"]["state_objects"].index(name)]
        return np.linalg.norm(p - p[0], axis=1)
    q = rec["state_fixture_qpos"][a:b + 1, pd.JOINTS.index(name)]
    return np.abs(q - q[0])


def stop_of(rec):
    """停的那一段（B、C 逐位相同，拿 C 的）。长度都是毫米，开度也是。"""
    m, t = rec["meta"], rec["meta"]["t"]
    e, k = t + pd.HOLD, m["instr"]
    P, q = rec["state_eef_pos"][t:e + 1], rec["state_gripper_qpos"][t:e + 1]
    v = np.linalg.norm(np.diff(P, axis=0), axis=1) / DT
    fast, wide = np.flatnonzero(v >= STILL), q[:, 0] - q[:, 1]
    kind, table = class_of(rec, t)
    begin, end = touching(rec, t - 1), touching(rec, e - 1)
    R, held = mat(rec["state_eef_quat"][t:e + 1]), []
    for o in pd.THINGS:                                             # 手里的：合着，两指在第 t 步都碰着同一个能动的物体
        side = {s for b, x in begin.items() if b.startswith(o) for s in x}
        if kind == "合着碰着" and {"左指", "右指"} <= side:
            p = rec["state_obj_pos"][t:e + 1, m["state_objects"].index(o)]
            rel = np.einsum("nji,nj->ni", R, p - P)                 # 在手的坐标系里
            after = {s for b, x in end.items() if b.startswith(o) for s in x}
            held.append({"thing": o, "slip": 1e3 * float(np.linalg.norm(rel - rel[0], axis=1).max()), "after": "两指还都碰着" if {"左指", "右指"} <= after else "手已经不碰它" if not after else "未知"})
    a, b = pd.WORK[k]
    most = lambda name: None if name is None else float(moved(rec, name, t, e).max())
    return {"drift": 1e3 * float(np.linalg.norm(P - P[0], axis=1).max()), "still": None if len(fast) and fast[-1] == pd.HOLD - 1 else int(fast[-1]) + 2 if len(fast) else 1,
            "wide_max": 1e3 * float(np.abs(wide - wide[0]).max()), "wide_end": 1e3 * float(wide[-1] - wide[0]), "class": kind, "table_only": table, "left": pd.leftover(t), "held": held, "touch": sorted(begin),
            "work_pause": most(a), "under_pause": most(b), "others_pause": {o: most(o) for o in others(k)}}


def others(k):
    """旁边不相干的物体。"""
    return [o for o in pd.THINGS if o not in pd.WORK[k]]


def row_of(rec):
    m, T, own = rec["meta"], len(rec["action_cmd"]), rec["own"]
    end = None
    if m["arm"] in pd.PAUSED:
        go = own[m["t"] + pd.HOLD] == 1                             # 续做第一步
        end = END[0] if not m["end_pred"] else END[1] if go else END[2] if m["first"] is not None else END[3]
    k = m["instr"]
    name = pd.WORK[k][1]
    return {"arm": m["arm"], "instr": k, "episode": m["episode"], "start": m["start"], "seed": m["seed"], "t": m["t"], "success": bool(m["success"]), "ten": bool(m["ten"]), "first": m["first"], "task_steps": m["task_steps"],
            "strict": bool(m["success"]) and not (m["end_pred"] or False), "end": end, "achieved": m["achieved"],
            "under": None if name is None else float(moved(rec, name, 0, T)[-1]), "others": {o: float(moved(rec, o, 0, T)[-1]) for o in others(k)}}


# ======================================================================
# 配对差、判据、预测
# ======================================================================
def grid(rows, arm, key):
    """→ [11, 回合数] 的 0/1。"""
    out = np.full((pd.INSTRUCTIONS, pd.EPISODES), -1)
    for r in rows:
        if r["arm"] == arm:
            out[r["instr"], r["episode"]] = int(r[key])
    assert (out >= 0).all()
    return out


def picks():
    return np.random.default_rng(pd.CI_SEED).integers(0, pd.STARTS, (pd.DRAWS, pd.INSTRUCTIONS, pd.STARTS))


def averaged(D, use=None, instr=None):
    """D [11, 回合]：每个编号的差。use：哪些编号算在内；instr：哪几条指令。→ (11 条等权的差, 95% 区间, 每条的区间)；差是精确分数。"""
    instr = range(pd.INSTRUCTIONS) if instr is None else instr
    use = np.ones(D.shape, bool) if use is None else use
    pick, start, point, draw, each = picks(), np.arange(pd.EPISODES) % pd.STARTS, [], [], {}
    for k in instr:
        tot, cnt = np.bincount(start, D[k] * use[k], pd.STARTS).round().astype(int), np.bincount(start, use[k], pd.STARTS).astype(int)
        if not cnt.sum():
            return None, None, {}
        point.append(Fraction(int(tot.sum()), int(cnt.sum())))
        c = cnt[pick[:, k]].sum(1)
        draw.append(tot[pick[:, k]].sum(1) / np.where(c, c, 1) if c.all() else np.full(pd.DRAWS, np.nan))
        each[k] = [float(q) for q in np.quantile(draw[-1], [0.025, 0.975])]
    avg = np.mean(draw, axis=0)
    return sum(point) / len(point), None if np.isnan(avg).any() else [float(q) for q in np.quantile(avg, [0.025, 0.975])], each


def contrast(X, Y, use=None, instr=None):
    """X − Y，以 Y 为参照。lost = Y 成而 X 败，won = Y 败而 X 成；ratio = lost / Y 成功的回合数，分母为零记 None（不可算）。"""
    on, D = np.ones(X.shape, bool) if use is None else use, X - Y
    ks = list(range(pd.INSTRUCTIONS) if instr is None else instr)
    f, ci, each = averaged(D, use, instr)
    cell = lambda ks: {"n": int(on[ks].sum()), "x": int((X * on)[ks].sum()), "y": int((Y * on)[ks].sum()), "lost": int(((D < 0) & on)[ks].sum()), "won": int(((D > 0) & on)[ks].sum())}
    ratio = lambda c: dict(c, ratio=c["lost"] / c["y"] if c["y"] else None)
    start, per = np.arange(pd.EPISODES) % pd.STARTS, {}
    for k in ks:
        c = ratio(cell([k]))
        per[k] = dict(c, diff=(c["won"] - c["lost"]) / c["n"] if c["n"] else None, ci=each.get(k), p_mcnemar=mcnemar_exact(c["won"], c["lost"]), p_flip=signflip_exact(np.bincount(start, D[k] * on[k], pd.STARTS).round().astype(int).tolist()))
    return dict(ratio(cell(ks)), diff=None if f is None else float(f), exact=None if f is None else [f.numerator, f.denominator], ci=ci, each=per)


PAIRS = (("C", "A"), ("D", "A"), ("C", "D"), ("B", "A"), ("C", "B"))


def tests(rows):
    """判据（主口径 C − A）、另外几个差、交互、副口径、敏感性。"""
    S, H = ({w: grid(rows, w, key) for w in pd.ARMS} for key in ("success", "ten"))
    strict = {w: grid(rows, w, "strict") for w in pd.ARMS}
    left = np.zeros(S["A"].shape, bool)
    for r in rows:
        if r["arm"] == "C":
            left[r["instr"], r["episode"]] = pd.leftover(r["t"]) > 0
    main = contrast(S["C"], S["A"])
    inter = lambda Z: dict(zip(("diff", "ci"), (lambda f, ci, each: (float(f), ci))(*averaged((Z["C"] - Z["B"]) - (Z["D"] - Z["A"])))))
    return {"passed": 100 * main["ci"][0] > pd.MARGIN, "main": {f"{a}-{b}": contrast(S[a], S[b]) for a, b in PAIRS}, "left": contrast(S["C"], S["B"], use=left), "interaction": inter(S),
            "ten": {f"{a}-{b}": contrast(H[a], H[b]) for a, b in PAIRS}, "ten_interaction": inter(H), "ten_passed": 100 * contrast(H["C"], H["A"])["ci"][0] > pd.MARGIN,
            "strict": contrast(strict["C"], S["A"]), "no4": contrast(S["C"], S["A"], instr=[k for k in range(pd.INSTRUCTIONS) if k != pd.DEMO])}


def predictions(rows, stops, T):
    """都按未舍入的点估计判，区间含两端。stops：{(指令, 回合): stop_of}。"""
    say = lambda x: "不可判" if x is None else "成立" if x else "不成立"
    F = {k: Fraction(*v["exact"]) * 100 for k, v in T["main"].items()}
    A, B, C = ({(r["instr"], r["episode"]): r for r in rows if r["arm"] == w} for w in "ABC")
    rate = {}
    for c in ("合着碰着", "张着没碰"):
        n = [i for i, s in stops.items() if s["class"] == c and A[i]["success"]]
        rate[c] = (sum(not C[i]["success"] for i in n), len(n))
    drift = [s["drift"] for s in stops.values()]
    mid, top = float(np.median(drift)), max(drift)
    n3 = [i for i, s in stops.items() if s["left"] > 0 and A[i]["success"]]
    d3 = sum(B[i]["success"] != C[i]["success"] for i in n3)
    (x, nx), (y, ny) = rate["合着碰着"], rate["张着没碰"]
    pct = lambda a, b: f"{a}/{b}" + (f" = {100 * a / b:.1f}%" if b else "")
    num, ok = lambda f: f"{float(f):+.2f}", lambda f, a, b: a <= f <= b
    return [["Claude 1", "C − A 在 −3～+1 个百分点之间，判据过", f"{num(F['C-A'])}，{'过' if T['passed'] else '没过'}", say(ok(F["C-A"], -3, 1) and T["passed"])],
            ["Claude 2", "D − A 在 −2～+2 之间", num(F["D-A"]), say(ok(F["D-A"], -2, 2))],
            ["Claude 3", "B − A 在 −2～+1 之间", num(F["B-A"]), say(ok(F["B-A"], -2, 1))],
            ["Claude 4", "A 做成的里，C 丢掉的比例：停在“合着碰着”高于“张着没碰”", f"{pct(x, nx)}，{pct(y, ny)}", say(None if not nx or not ny else Fraction(x, nx) > Fraction(y, ny))],
            ["Claude 5", "停住以后手心最远偏移，中位 ≤ 10 毫米，最多 ≤ 30 毫米", f"中位 {mid:.2f}，最多 {top:.2f}", say(mid <= 10 and top <= 30)],
            ["Astra 1", "主口径 C − A 在 −4～0 之间（含两端），判据过", f"{num(F['C-A'])}，{'过' if T['passed'] else '没过'}", say(ok(F["C-A"], -4, 0) and T["passed"])],
            ["Astra 2", "主口径 B − A 在 −3～+1 之间（含两端）", num(F["B-A"]), say(ok(F["B-A"], -3, 1))],
            ["Astra 3", "还有剩下的动作、而且 A 做成的里，B 和 C 做成与否不同的占 ≥ 3%", pct(d3, len(n3)), say(None if not n3 else Fraction(d3, len(n3)) >= Fraction(3, 100))],
            ["Astra 4", "停住以后手心最远偏移，中位 < 10 毫米，而且至少有 1 个超过 10 毫米", f"中位 {mid:.2f}，超过的 {sum(d > 10 for d in drift)} 个", say(mid < 10 and top > 10)]]


if __name__ == "__main__":
    q = np.array([[0, 0, np.sin(0.2), np.cos(0.2)]])
    assert np.allclose(mat(q)[0] @ [1, 0, 0], [np.cos(0.4), np.sin(0.4), 0]) and np.allclose(quat_turn(q[0], [0, 0, 0, 1]), [0, 0, 0.4])
    print("评分自检通过（边界例子见 pause_synth.py）")
