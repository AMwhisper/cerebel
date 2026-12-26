"""放完先抬手，再移位：离线重算每个回合该怎么走、逐位比较、每个回合一行、配对差、两条判据、预测（设计见 docs/gen2/retreat.md 第 5、6、10 节）。只用 numpy，只读逐步记录，不导入 runtime。

时间：第 t 步从 1 数，s_t = 执行后的 State，按步的数组第 t 步在第 t−1 行。s = 停满（放好报完成 r 之后 60 步）；要移位而且这一支要插的，插 s+1 … s+20，移位从其后开始，n 步；e = 移位走完那一步。
replay    到 s 为止用 C 的离线推算（pickwait_stats.replay）；之后只看 State 和起始区域：该不该移位（只在 s 查一次）、插没插满、净升多少、移位每一步的相和命令（从插完那一刻的位姿起）、停在哪、为什么
丢在移位  s 时碗在位、而且要移位的（"适用"）才算：e 那一步不在位。没退开的，终点是第 20 步；中途到上限的，终点是实际停的那一步，另外标出。
          中间变假、终点又为真的另列为短暂变化。碗在位 = 目标谓词为真
整串      最后一步，碗在说的地方，炉子也开着；没退开交还的一律算没做成
配对差    同编号的两支，0/1 之差的平均。区间：50 个起点整簇重抽 10,000 次，default_rng(20261231)，各去向共用同一批抽样。整簇符号翻转从同一个种子重新开始
"""
from fractions import Fraction

import numpy as np

from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pickwait_stats as ps
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation.confirm_rules import first_run
from cerebel.evaluation.follow import mcnemar_exact
from cerebel.evaluation.handoff_design import PHASES
from cerebel.evaluation.pickwait_design import CARRIERS, CODES, PICK, REST, STARTS, STOVE
from cerebel.evaluation.redirect_design import DONE_HOLD, TEXT
from cerebel.evaluation.retreat_design import CABINET, CI_SEED, DRAWS, FULL_N, HALF_N, INSERT, MARGIN, NEED, NOT_CLEAR, OTHERS, STILL, STILL_MOVE, WAYS

SPEED, TURN, POS_TOL, ANG_TOL, PHASE_MAX = 0.05, 0.5, 0.005, np.radians(2.0), 60      # 与移位器各写一份，单元测试核对相同
REGION_K, REGION_MIN = 3.0, 0.03
ARM_KEYS = ("cap_q", "cap_goal_ori", "cap_ee_ori", "cap_limit")
GAVE_UP = f"handback:{NOT_CLEAR}"
TOL = 1e-9
pct = lambda x: f"{100 * float(x):.1f}%"
pts = lambda x: f"{100 * float(x):+.1f}"


# ======================================================================
# 离线重算
# ======================================================================
def cut(v, most):
    n = np.linalg.norm(v)
    return v if n <= most else v * (most / n)


def moves(P, Q, region, a, T):
    """移位从第 a 步之后开始（用 s_a 的位姿）→ (每步的相 [n], 命令 [n, 7]（米、弧度、夹爪）, 走完没有)。最多看到第 T 步。"""
    tp, tq = np.asarray(region["pos_mean"], float), np.asarray(region["quat_mean_xyzw"], float)
    top = max(P[a][2], tp[2])
    goal, face = (np.r_[P[a][:2], top], np.r_[tp[:2], top], tp, tp), (Q[a], Q[a], Q[a], tq)

    def there(i, t):
        if i == 3:
            return np.linalg.norm(ps.quat_turn(tq, Q[t])) < ANG_TOL
        return np.linalg.norm(P[t][:2] - tp[:2]) < POS_TOL if i == 1 else abs(P[t][2] - goal[i][2]) < POS_TOL
    i, k, t, ph, cmd = 0, 0, a, [], []
    while True:
        while i < 4 and (k >= PHASE_MAX or there(i, t)):
            i, k = i + 1, 0
        if i == 4 or t == T:
            return np.array(ph, int), np.array(cmd).reshape(-1, 7), i == 4
        ph.append(i)
        cmd.append(np.r_[cut(goal[i] - P[t], SPEED), cut(ps.quat_turn(face[i], Q[t]), TURN), -1.0])
        t, k = t + 1, k + 1


def region_check(rec, region, t):
    """第 t 步之后，手心离起始区域的距离和阈值（米）。"""
    return float(np.linalg.norm(rec["state_eef_pos"][t] - np.asarray(region["pos_mean"]))), max(REGION_K * region["rms_radius"], REGION_MIN)


def replay(rec, region):
    m, T, P = rec["meta"], len(rec["action_cmd"]), rec["state_eef_pos"]
    c, limit = ps.replay(dict(rec, meta=dict(m, then=[], tail=REST))), m["limit"]
    x = {k: c[k] for k in ("f", "picked", "window", "said", "r")} | {"s": None, "outside": None, "insert": 0, "rise": None, "clear": None, "a": None, "phase": np.zeros(0, int), "cmd": np.zeros((0, 7)), "move": 0, "e": None, "moved_all": False, "r2": None}
    if c["finish"] != "plan_complete":
        return dict(x, end=c["end"], finish=c["finish"])
    s = x["s"] = c["end"]
    over = dict(end=limit, finish="max_total_steps")
    if s == limit:
        return x | over
    d, thr = region_check(rec, region, s)
    x["outside"], a = d > thr, s
    if x["outside"] and WAYS[m["way"]] is not None:
        a = s + INSERT
        x["insert"] = min(a, limit) - s
        if a > limit:
            return x | over
        if a > T:
            return dict(x, end=a, finish="插到一半就没有了")
        x["rise"] = float(P[a][2]) - float(P[s][2])
        if m["way"] == "retreat":
            x["clear"] = x["rise"] >= NEED
            if not x["clear"]:
                return dict(x, e=a, end=a, finish=GAVE_UP)
        if a == limit:
            return dict(x, e=a) | over
    x["a"] = a
    if x["outside"]:
        x["phase"], x["cmd"], x["moved_all"] = moves(P, rec["state_eef_quat"], region, a, T)
        x["move"] = len(x["phase"])
        x["e"] = a + x["move"]
        if not x["moved_all"]:
            return x | (over if x["e"] == limit else dict(end=None, finish="移位到一半就没有了"))
    b = a + x["move"]
    r2 = first_run(np.asarray(rec["pred_stove"], bool)[b:b + ps.STOVE_MAX], DONE_HOLD)
    x["r2"] = None if r2 is None else b + r2
    end, finish = (b + ps.STOVE_MAX, "handback:timeout") if r2 is None else (x["r2"] + m["tail"], "plan_complete")
    if end > limit:
        x["r2"] = x["r2"] if x["r2"] and x["r2"] <= limit else None
        return x | over
    return dict(x, end=end, finish=finish)


def holds(x, T, rise):
    """每一段停住：(从第几步之后开始, 到第几步, 高度加多少, 夹爪)。插的那段和它前面停满的那段参照不同。"""
    out = [(x["f"], x["said"] or T, 0.0, 1.0)] if x["f"] else []
    out += [(x["r"], x["s"] or T, 0.0, -1.0)] if x["r"] else []
    out += [(x["s"], x["s"] + x["insert"], rise, -1.0)] if x["insert"] else []
    return out + ([(x["r2"], T, 0.0, -1.0)] if x["r2"] else [])


def hold_gap(rec, x):
    """停住的每一步（含插的）：命令与从 State 重算的差的最大值。→ (步数, 其中插的, 最大差)。"""
    P, Q, cmd, n, worst = rec["state_eef_pos"], rec["state_eef_quat"], rec["action_cmd"], 0, 0.0
    for a, b, up, grip in holds(x, len(cmd), WAYS[rec["meta"]["way"]] or 0.0):
        goal = P[a] + np.array([0.0, 0.0, up])
        for t in range(a, b):
            want = np.r_[cut(goal - P[t], SPEED) / SPEED, cut(ps.quat_turn(Q[a], Q[t]), TURN) / TURN, grip]
            worst, n = max(worst, float(np.abs(want - cmd[t]).max())), n + 1
    return n, x["insert"], worst


def move_gap(rec, x):
    """移位每一步的命令与重算的差的最大值 → (步数, 最大差)。"""
    a, n = x["a"], x["move"]
    return (n, float(np.abs(rec["action_cmd"][a:a + n] * np.r_[[SPEED] * 3, [TURN] * 3, 1] - x["cmd"]).max())) if n else (0, 0.0)


def self_check(rec, region):
    """一个记录自己前后对不对得上 → 问题列表。触发、窗口、停点、插的步、移位、计数、采样、报过的事，全部从逐步的数组和 State 重新算。"""
    m, bad = rec["meta"], []
    T, k = m["steps"], m["target"]
    ok = lambda cond, what: None if cond else bad.append(what)
    for key in (*hs.STEP_KEYS, *ps.EXTRA, "contact_mask", "away", *ARM_KEYS):
        ok(key in rec and len(rec[key]) == T, f"{key} 的长度")
    for key in hs.STATE_KEYS:
        ok(key in rec and len(rec[key]) == T + 1, f"{key} 的长度")
    if bad:
        return bad
    x = replay(rec, region)
    ok((T, m["finish"], m["f"]) == (x["end"], x["finish"], x["f"]), f"停在 {T} 步（{m['finish']}，触发 {m['f']}），离线算是 {x['end']}（{x['finish']}，触发 {x['f']}）")
    ok(m["carrier_text"] == CARRIERS[m["carrier"]], "载体")
    if bad:
        return bad
    f, said, r, s, a, r2, ins, n = (x[q] for q in ("f", "said", "r", "s", "a", "r2", "insert", "move"))
    # 每一步属于哪一段
    stage, hold, instr, away, move = np.zeros(T, int), np.zeros(T, int), np.full(T, CODES.index(PICK)), np.zeros(T, int), np.zeros(T, bool)
    if said:
        stage[said:], instr[said:] = 1, CODES.index(TEXT[k])
    if s:
        stage[s:], instr[s:] = 2, CODES.index(STOVE)
    for p, q, _, grip in holds(x, T, 0.0):
        hold[p:q] = grip
    away[s or 0:(s or 0) + ins] = np.arange(1, ins + 1)
    instr[hold != 0] = -1
    if n:
        move[a:a + n] = True
    ok(np.array_equal(rec["stage"], stage) and np.array_equal(rec["hold"], hold) and np.array_equal(rec["instr"], instr), "每一步的段、停住或指令")
    ok(np.array_equal(rec["away"], away), "插的步")
    phase = np.full(T, -1)
    phase[move] = x["phase"]
    ok(np.array_equal(rec["phase"], phase), "移位每一步的相")
    policy = (hold == 0) & ~move
    nan = np.isnan(rec["action_policy"])
    ok(np.array_equal(nan.all(1), ~policy) and np.array_equal(nan.any(1), ~policy) and not m["missing"], "action_policy 的缺失不等于停住和移位的步，或有标为缺失的")
    for key in (*hs.STEP_KEYS[1:], *hs.STATE_KEYS, *ARM_KEYS):
        ok(rec[key].dtype.kind != "f" or np.isfinite(rec[key]).all(), f"{key} 有 NaN")
    ok(np.array_equal(rec["pred"], rec["pred1"]) and (rec["action_cmd"][move | (away > 0), -1] == -1).all(), "pred 应当就是炉子的谓词；插和移位时应当张着爪")
    ok(np.array_equal(rec["cap_q"], rec["flat"][:-1, 1:8]), "手臂记录的关节角与扁平状态不同")
    # 命令
    ok(hold_gap(rec, x)[2] < TOL, f"停住或插的命令与重算的差 {hold_gap(rec, x)[2]:.1e}")
    ok(move_gap(rec, x)[1] < TOL, f"移位的命令与重算的差 {move_gap(rec, x)[1]:.1e}")
    # 起始区域只在 s 查一次；插的起点和净升高
    c = m["start_checks"]
    ok(len(c) == (s is not None) and all(y["instruction"] == STOVE and y["step"] == s for y in c), "起始区域只在停满那一刻查")
    if c and s and x["outside"] is not None:
        d, thr = region_check(rec, region, s)
        ok(abs(c[0]["dist"] - d) < 1e-12 and abs(c[0]["threshold"] - thr) < 1e-12 and c[0]["outside"] == x["outside"], "离起始区域的距离")
        ok(c[0]["repositioned"] == (n > 0 and x["moved_all"]), "移没移位")
        if n and x["moved_all"]:
            ok(c[0]["steps"] == n and [int((x["phase"] == i).sum()) for i in range(4)] == [c[0]["phase_steps"][p] for p in PHASES] and abs(c[0]["dist_after"] - region_check(rec, region, a + n)[0]) < 1e-12, "移位各相的步数或移完的距离")
    want = [{"step": s, "z": float(rec["state_eef_pos"][s][2]), "rise": x["rise"]}] if ins else []
    ok(m["inserts"] == want, f"插的起点或净升高 {m['inserts']}，应为 {want}")
    # 完成计数、采样
    count, take, c1, left = np.zeros(T, int), np.zeros(T, bool), 0, 0
    for i in range(T):
        if not policy[i]:
            c1 = left = 0
            continue
        if i and stage[i] != stage[i - 1]:
            c1 = left = 0
        c1 = c1 + 1 if stage[i] and rec["pred_stove" if stage[i] == 2 else f"pred{k}"][i] else 0
        take[i], count[i] = left == 0, c1
        left = (left or m["n_action_steps"]) - 1
    ok(np.array_equal(rec["count"], count), "完成计数")
    ok(np.array_equal(rec["sampled"], take) and [y["step"] for y in m["samples"]] == (np.flatnonzero(take) + 1).tolist(), "采样的步：停住、插、移位时不采")
    ok(all(y["instr"] == instr[y["step"] - 1] and y["hist"] == rs.history_digest(rec, y["step"]) for y in m["samples"]), "采样时的指令或观测历史")
    # 报过的事
    say = [(x["picked"], "picked", PICK)] if x["picked"] else []
    say += [(r, "done", TEXT[k])] if r else []
    say += [(s, "ready", TEXT[k])] if s else []
    say += [(r2, "done", STOVE)] if r2 else []
    say += [(T, "handback", PICK if not said else STOVE if s else TEXT[k])] if x["finish"].startswith("handback") else []
    got = [(y["step"], y["kind"], y["text"]) for y in m["marks"] if y["kind"] not in ("stalled", "reposition")]
    ok(got == say, f"报过的事 {got}，应为 {say}")
    return bad


# ======================================================================
# 逐位比较
# ======================================================================
def arm_prefix(a, b, n):
    """轻的手臂记录前 n 步不同的项。"""
    d = [k for k in ARM_KEYS if not hs.same(a[k][:n], b[k][:n])]
    pick = lambda r: [r[k][r["cap_contact_step"] < n].tolist() for k in ("cap_contact_step", "cap_contact_body", "cap_contact_force", "cap_contact_subs")]
    return d + ([] if a["cap_bodies"].tolist() == b["cap_bodies"].tolist() and pick(a) == pick(b) else ["机器人的接触"])


def against(new, base, region):
    """同编号、同去向的一支与原样：到停满为止逐位相同；没走到停满，或者不用移位的，整条相同。→ (比过的步数, 整条都比了没有, 不同的项)。"""
    m, o, x = new["meta"], base["meta"], replay(base, region)
    whole = x["s"] is None or not x["outside"]
    n = o["steps"] if whole else x["s"]
    d = [k for k in ("seed", "start", "f", "z0", "carrier_text") if m[k] != o[k]]
    d += hs.prefix_diff(new, base, n, ps.EXTRA) + arm_prefix(new, base, n) + ([] if ps.shared(m, n) == ps.shared(o, n) else ["采样"])
    if whole:
        d += ps.whole_diff(new, base)[1] + ([] if hs.same(new["away"], base["away"]) else ["away"])
    else:
        d += [] if [y for y in m["marks"] if y["step"] <= n] == [y for y in o["marks"] if y["step"] <= n] else ["报过的事"]
    return n, whole, d


def late_noise(rec, s):
    """开炉子那一段每次采样之前的随机流。"""
    return ps.noise(rec["meta"], s)


# ======================================================================
# 每个回合一行
# ======================================================================
def tilt(q):
    """碗的竖轴离竖直多少度。"""
    return np.degrees(np.arccos(np.clip(rs.rot(q)[..., 2, 2], -1, 1)))


def inserted(rec, s, k, hand):
    """插的 20 步：第 5、10、20 步升了多少；水平最多漂、朝向最多变多少；碗最多被带起、推动、转多少，离竖直从几度到几度；手碰着碗几步；最后 10 步碗静没静。没插满的不算。"""
    P, Q, B = rec["state_eef_pos"][s:s + INSERT + 1], rec["state_eef_quat"][s:s + INSERT + 1], rs.bowl(rec)[s:s + INSERT + 1]
    i = rec["meta"]["state_objects"].index(rs.BOWL)
    O = np.asarray(rec["state_obj_quat"])[s:s + INSERT + 1, i]
    last = slice(s + INSERT - STILL, s + INSERT)                    # 第 11～20 步
    D = rs.relative(rec, k)[s + INSERT - STILL + 1:s + INSERT + 1]
    return {"up": {n: 100 * float(P[n, 2] - P[0, 2]) for n in (5, 10, 20)}, "drift": 1000 * float(np.linalg.norm(P[:, :2] - P[0, :2], axis=1).max()), "turn": float(np.degrees(np.linalg.norm(ps.quat_turn(Q[0], Q), axis=1)).max()),
            "bowl_up": 1000 * float((B[:, 2] - B[0, 2]).max()), "bowl_push": 1000 * float(np.linalg.norm(B[:, :2] - B[0, :2], axis=1).max()), "bowl_turn": float(np.degrees(np.linalg.norm(ps.quat_turn(O[0], O), axis=1)).max()), "tilt": [float(tilt(O[0])), float(tilt(O[-1]))],
            "touch": int(hand[s:s + INSERT].sum()), "still": bool(np.asarray(rec[f"pred{k}"], bool)[last].all() and not hand[last].any() and np.linalg.norm(D - D[0], axis=1).max() < STILL_MOVE)}


def row_of(rec, region, q_star):
    """一个回合一行。没走到停满的，移位那几项都是 None（不适用），不算保住了。"""
    m, x, T = rec["meta"], replay(rec, region), len(rec["action_cmd"])
    k, s, ins, n, e = m["target"], x["s"], x["insert"], x["move"], x["e"]
    pred, stove, t = np.asarray(rec[f"pred{k}"], bool), np.asarray(rec["pred_stove"], bool), rs.touch(rec)
    row = {key: m[key] for key in ("way", "target", "episode", "start", "seed", "steps", "finish")} | {key: x[key] for key in ("f", "said", "r", "s", "outside", "insert", "rise", "clear", "a", "move", "e", "r2")}
    row.update(goal_end=bool(pred[-1]), stove_end=bool(stove[-1]), whole=bool(pred[-1] and stove[-1] and x["finish"] != GAVE_UP), here=None, apply=False, lost=None, brief=None, limit=None, stuck=None, stove_lost=None, insert_info=None, level_at=None, hit_at=None)
    if x["finish"] == "max_total_steps":
        row["limit"] = "没走到停满" if s is None else "停满那一刻" if s == T else "插" if ins and T <= s + ins else "移位" if x["outside"] and not x["moved_all"] else "开炉子"
    if s is None:
        return row
    row["here"] = bool(pred[s - 1])
    if not x["outside"]:
        return dict(row, stove_lost=bool(row["here"] and not pred[-1]))
    end = T if e is None else e                                     # 终点：移位走完；没退开的第 20 步；中途到上限的实际停的那步
    row["apply"] = row["here"]
    q4 = rec["flat"][s:end + 1, 4]
    out = q4 > q_star
    lim = rec["cap_limit"][s:end]
    B, hand = rs.bowl(rec), t["hand"]
    ph = np.r_[np.zeros(s, int) - 1, np.full(ins, -2), x["phase"]]  # 第 t 步在哪：−2 = 插
    seg = pred[s:end]
    row.update(end_seg=end, touch_insert=int(hand[s:s + ins].sum()), touch_move=int(hand[s + ins:end].sum()), touch_level=int((hand[s + ins:end] & (x["phase"] == 1)).sum()), who=sorted({str(c) for c, col in zip(rec["contact_class"], np.asarray(rec["contact_mask"]).T) if str(c) in rs.HANDS and col[s + ins:end].any()}),
               q4={"s": float(q4[0]), "after": float(q4[ins]), "max": float(q4.max()), "out_s": bool(out[0]), "out_after": bool(out[ins]), "went": int((out[1:] & ~out[:-1]).sum()), "back": int((~out[1:] & out[:-1]).sum()), "out_end": bool(out[-1])},
               limits={j: {side: [int((lim[:, a, b] > 0).sum()), float(lim[:, a, b].max(initial=0.0))] for b, side in enumerate(("low", "high"))} for a, j in enumerate(("4", "6"))},
               stuck=bool(x["moved_all"] and region_check(rec, region, end)[0] > region_check(rec, region, end)[1]) if n else None, insert_info=inserted(rec, s, k, hand) if ins == INSERT else None)
    if n and (x["phase"] == 1).any():
        row["level_at"] = x["a"] + int(np.argmax(x["phase"] == 1))   # 开始平移那一刻的状态
    hit = np.flatnonzero(hand[s + ins:end] & (x["phase"] >= 1)) if n else []
    row["hit_at"] = x["a"] + int(hit[0]) if len(hit) else None      # 开始平移以后第一次碰着碗的那步，用它开始时的状态
    if row["apply"]:
        lost = not pred[end - 1]
        row.update(lost=bool(lost), brief=bool(not lost and (~seg).any()))
        if (~seg).any():                                            # 最后一次由真变假
            v = np.r_[True, seg]
            turn = int(np.flatnonzero(v[:-1] & ~v[1:])[-1]) + s + 1
            row.update(turn=turn, where="插" if ph[turn - 1] == -2 else PHASES[ph[turn - 1]], drop=100 * float(B[s, 2] - B[end, 2]))
        row["stove_lost"] = bool(not lost and not pred[-1])
    return row


def why(r):
    """这一回合为什么没做成（可以有几条）；做成了就写做成。"""
    if r["whole"]:
        return "做成"
    if r["s"] is None:
        return f"没走到停满（{r['finish']}）"
    out = [] if r["here"] else ["停满时碗已经不在位"]
    out += ["没退开"] if r["finish"] == GAVE_UP else []
    if r["lost"]:
        out.append(f"碗丢在{WHERE[r['where']]}，停满后第 {r['turn'] - r['s']} 步，低了 {r['drop']:.1f} 厘米")
    out += ["移位没到位"] if r["stuck"] else []
    out += ["碗丢在开炉子"] if r["stove_lost"] else []
    out += [f"到上限（{r['limit']}）"] if r["limit"] else []
    return "，".join(out + ([] if r["stove_end"] or r["finish"] == GAVE_UP else ["炉子没开"]))


WHERE = {"插": "插的那段"} | dict(zip(PHASES, ("移位（抬升）", "移位（平移）", "移位（下降）", "移位（转向）")))


# ======================================================================
# 配对差、判据、预测
# ======================================================================
def contrast(rows, a, b, targets, n, key):
    """支 a − 支 b，各去向编号 0 … n−1。key = whole 或 lost；lost 只在两支都适用的编号上比（到停满为止相同，所以适不适用也相同）。"""
    by = {(r["way"], r["target"], r["episode"]): r for r in rows}
    P = [(by[a, k, e], by[b, k, e]) for k in targets for e in range(n)]
    assert all(x["apply"] == y["apply"] and x["seed"] == y["seed"] for x, y in P)
    P = [q for q in P if key == "whole" or q[0]["apply"]]
    d, start = np.array([int(x[key]) - int(y[key]) for x, y in P], int), np.array([x["start"] for x, _ in P], int)
    tot, cnt = np.bincount(start, d, STARTS).round().astype(int), np.bincount(start, minlength=STARTS)
    win, lose = int((d > 0).sum()), int((d < 0).sum())
    out = {"n": len(P), "a": sum(bool(x[key]) for x, _ in P), "b": sum(bool(y[key]) for _, y in P), "win": win, "lose": lose, "diff": None, "ci": None, "p_flip": None, "p_mcnemar": mcnemar_exact(win, lose) if len(targets) == 1 and win + lose else None}
    if not len(P):
        return out
    pick = np.random.default_rng(CI_SEED).integers(0, STARTS, (DRAWS, STARTS))
    out["diff"], c = float(Fraction(win - lose, len(P))), cnt[pick].sum(1)
    out["ci"] = [float(q) for q in np.quantile(tot[pick].sum(1) / c, [0.025, 0.975])] if (c > 0).all() else None      # 有一次抽样里一对适用的都没有：不给区间
    if win + lose:
        sign = np.random.default_rng(CI_SEED).integers(0, 2, (DRAWS, STARTS)) * 2 - 1
        out["p_flip"] = float((1 + np.sum(np.abs(sign @ tot) >= abs(tot.sum()))) / (DRAWS + 1))
    return out


def tests(rows):
    """两条判据；柜顶前 200 对上的三个差；柜顶 400 对、炉子、盘子各自的差。"""
    one, two = contrast(rows, "retreat", "as_is", (CABINET,), FULL_N, "whole"), contrast(rows, "retreat", "as_is", OTHERS, HALF_N, "whole")
    trio = {f"{a}-{b}": {key: contrast(rows, a, b, (CABINET,), HALF_N, key) for key in ("whole", "lost")} for a, b in (("retreat", "as_is"), ("wait", "as_is"), ("retreat", "wait"))}
    return {"one": dict(one, passed=one["ci"][0] > 0), "two": dict(two, passed=100 * two["ci"][0] > MARGIN), "trio": trio, "lost": contrast(rows, "retreat", "as_is", (CABINET,), FULL_N, "lost"),
            "each": {str(k): {key: contrast(rows, "retreat", "as_is", (k,), HALF_N, key) for key in ("whole", "lost")} for k in OTHERS}}


def predictions(rows, T):
    """都按未舍入的点估计判。"""
    say = lambda ok: "成立" if ok else "不成立"
    of = lambda w, k: [r for r in rows if r["way"] == w and r["target"] == k]
    lost = {w: sum(r["lost"] is True for r in of(w, CABINET)) for w in ("as_is", "retreat")}
    gave = {k: sum(r["finish"] == GAVE_UP for r in of("retreat", k)) for k in (CABINET, *OTHERS)}
    F = lambda c: Fraction(c["win"] - c["lose"], c["n"])
    one, two, t = F(T["one"]), F(T["two"]), {k: v["whole"] for k, v in T["trio"].items()}
    P = lambda x: Fraction(x) / 100
    judged = lambda c: f"判据{'通过' if c['passed'] else '没过'}"
    rw, wa = F(t["retreat-wait"]), F(t["wait-as_is"])
    return [("Claude 1", "柜顶丢在移位的（含插的那段）：原样 ≥ 10 个，退开 ≤ 1 个", f"原样 {lost['as_is']}，退开 {lost['retreat']}", say(lost["as_is"] >= 10 and lost["retreat"] <= 1)),
            ("Claude 2", "柜顶整串的差在 +3～+8 个百分点之间，第 1 条判据过", f"{pts(one)}，{judged(T['one'])}", say(P(3) <= one <= P(8) and T["one"]["passed"])),
            ("Claude 3", "炉子和盘子合起来，差在 −1.5～+1.5 个百分点之间，第 2 条判据过", f"{pts(two)}，{judged(T['two'])}", say(P("-1.5") <= two <= P("1.5") and T["two"]["passed"])),
            ("Claude 4", "没退开的：柜顶 1～8 个，炉子和盘子 0 个", f"柜顶 {gave[CABINET]}，炉子 {gave[1]}，盘子 {gave[9]}", say(1 <= gave[CABINET] <= 8 and not gave[1] and not gave[9])),
            ("Claude 5", "柜顶前 200 对的整串做成率，退开 − 多等为正，且多等 − 原样在 −1～+1 个百分点之间（含两端）", f"退开 − 多等 {pts(rw)}，多等 − 原样 {pts(wa)}", say(rw > 0 and P(-1) <= wa <= P(1))),
            ("Astra 1", "柜顶 400 对，退开比原样整串做成净多 ≥ 8 个", f"{T['one']['win'] - T['one']['lose']:+d}", say(T["one"]["win"] - T["one"]["lose"] >= 8)),
            ("Astra 2", "柜顶 400 对中按第 5 节算“丢在移位”，退开 ≤ 3 个，而且比原样少", f"退开 {lost['retreat']}，原样 {lost['as_is']}", say(lost["retreat"] <= 3 and lost["retreat"] < lost["as_is"])),
            ("Astra 3", "柜顶前 200 对，退开整串做成的个数严格高于多等", f"退开 {t['retreat-wait']['a']}，多等 {t['retreat-wait']['b']}", say(t["retreat-wait"]["a"] > t["retreat-wait"]["b"])),
            ("Astra 4", "炉子和盘子各 200 对，合并整串的差高于 −3 个百分点（只押点估计）", pts(two), say(two > P(-3)))]


if __name__ == "__main__":
    assert cut(np.array([3.0, 4.0]), 1).tolist() == [0.6000000000000001, 0.8] and pts(Fraction(-1, 40)) == "-2.5"
    print("离线推算自检通过（边界例子见 retreat_synth.py、tests/test_retreat.py）")
