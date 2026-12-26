"""移位时给"保持朝向"的力气封顶：从 State 重算移位的每一步、逐位比较、每个回合一行、选谁、两条判据、报表（设计见 docs/gen2/reposition_cap.md 第 4～8 节）。只用 numpy，离线读记录，不导入 runtime。

时间：第 t 步从 1 数，s_t 是执行后的状态；r 是第一件事报完成的步，移位是第 r+1 … r+n 步；k = t − r 是移位第几步。
replay     只看 State 和起始区域，照移位器的公式另写一遍：该不该移、每步在哪一相、位置和转动命令、原来的转动有多大、有没有被改动
外侧       关节 4 的角度 > q₄*（肘伸直的角度，从 robot.xml 算，见 jam_stats）
到位       不用移位，或者移完离起始区域不超过阈值；否则叫卡住
做成       最后一步两件事的谓词都为真
"""
from fractions import Fraction

import numpy as np

from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import jam_stats as js
from cerebel.evaluation.cap_design import (BY, CANDIDATES, CAPPED_PHASES, CI_SEED, D_CHAIN, DRAWS, MARGIN, MAX_BROKEN, NAMES, NEED_SAVED, OK_N, OTHERS, SHORT, STARTS, STUCK_LIKELY, STUCK_N, TINY, WAYS)
from cerebel.evaluation.confirm_rules import first_run
from cerebel.evaluation.follow import mcnemar_exact
from cerebel.evaluation.handoff_design import PHASES
from cerebel.evaluation.pickwait_stats import quat_turn

SPEED, TURN, POS_TOL, ANG_TOL, PHASE_MAX, FIRST_MAX = 0.05, 0.5, 0.005, np.radians(2.0), 60, 300      # 与移位器、中间层各写一份，单元测试核对相同
SUB = 25
META = ("r", "r2", "steps", "finish", "success", "strict", "end_pred", "stage_end", "holds", "seeds", "start_checks", "events", "commands", "trace", "control")
pct = lambda x: f"{100 * float(x):.1f}%"
pts = lambda x: f"{100 * float(x):+.1f}"


# ======================================================================
# 重算移位
# ======================================================================
def shorten(v, most):
    n = np.linalg.norm(v)
    return v if n <= most else v * (most / n)


def replay(rec, region, way):
    """→ {dist, threshold, moved, phase [n], cmd [n, 7]（米、弧度、夹爪）, base [n]（原来的转动角，弧度）, changed [n], ended}。记录在移位中途就停的，算到最后一步。"""
    P, Q, r, T = rec["state_eef_pos"], rec["state_eef_quat"], rec["meta"]["r"], len(rec["action_cmd"])
    tp, tq, cap = np.asarray(region["pos_mean"], float), np.asarray(region["quat_mean_xyzw"], float), WAYS[way]
    out = {"dist": float(np.linalg.norm(P[r] - tp)), "threshold": max(3.0 * region["rms_radius"], 0.03)}
    top = max(P[r][2], tp[2])
    goal, face = [np.r_[P[r][:2], top], np.r_[tp[:2], top], tp, tp], [Q[r], Q[r], Q[r], tq]

    def reached(i, t):
        if i == 1:
            return np.linalg.norm(P[t][:2] - goal[1][:2]) < POS_TOL
        return np.linalg.norm(quat_turn(tq, Q[t])) < ANG_TOL if i == 3 else abs(P[t][2] - goal[i][2]) < POS_TOL
    i, k, t, rows = 0, 0, r, []
    out["moved"] = out["dist"] > out["threshold"]
    while out["moved"]:
        while i < 4 and (reached(i, t) or k >= PHASE_MAX):
            i, k = i + 1, 0
        if i == 4 or t == T:
            break
        full = quat_turn(face[i], Q[t])
        turn = shorten(full, TURN)
        base, sent = float(np.linalg.norm(turn)), turn
        if cap is not None and i in CAPPED_PHASES:
            sent = shorten(turn, cap) if cap else TINY * (turn / base if base else np.array([0, 0, 1.0]))
        rows.append((i, np.r_[shorten(goal[i] - P[t], SPEED), sent, -1.0], base, sent is not turn))
        t, k = t + 1, k + 1
    return dict(out, ended=i == 4, phase=np.array([x[0] for x in rows], int), cmd=np.array([x[1] for x in rows]).reshape(-1, 7), base=np.array([x[2] for x in rows]), changed=np.array([x[3] for x in rows], bool))


def turn_of(A, B):
    """两组旋转矩阵之间的角（弧度），小角度也准：|(R − Rᵀ) 的轴| / 2 = sinθ。"""
    R = np.einsum("...ij,...kj->...ik", A, B)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1) / 2
    return np.arctan2(np.linalg.norm(v, axis=-1), (np.einsum("...ii->...", R) - 1) / 2)


def self_check(rec, region):
    """一个记录自己前后对不对得上 → 问题列表。报完成的步、移位的相和每一步命令、停点都从逐步的数组重新算。"""
    m, bad = rec["meta"], []
    T, r, way = m["steps"], m["r"], m["way"]
    ok = lambda cond, what: None if cond else bad.append(what)
    for k in (*hs.STEP_KEYS, *hs.CHAIN_KEYS, "contact_mask"):
        ok(k in rec and len(rec[k]) == T, f"{k} 的长度")
    for k in hs.STATE_KEYS:
        ok(k in rec and len(rec[k]) == T + 1, f"{k} 的长度")
    if bad:
        return bad
    seg, act, ph = rec["segment"], rec["actor"], rec["phase"]
    nan = np.isnan(rec["action_policy"])
    ok(np.array_equal(nan.all(1), act == 1) and np.array_equal(nan.any(1), act == 1) and np.array_equal(ph >= 0, act == 1), "action_policy 的缺失、移位的相与移位步对不上")
    for k in (*hs.STEP_KEYS[1:], *hs.STATE_KEYS):
        ok(rec[k].dtype.kind != "f" or np.isfinite(rec[k]).all(), f"{k} 有 NaN")
    ok(not m["missing"] and r == first_run(rec["pred"][:FIRST_MAX], 10), f"第一件事报完成的步 {r}")
    ok(m["end_pred"] == [bool(rec["pred"][-1]), bool(rec["pred2"][-1])] and m["success"] == all(m["end_pred"]) and m["strict"] == (m["success"] and m["r2"] is not None), "结束时的谓词或成败的口径")
    if bad:
        return bad
    if r is None:
        ok(T == FIRST_MAX and m["finish"] == "timeout" and not seg.any() and not act.any() and m["start_checks"] == [], "第一件事没做成时应当走满 300 步就结束")
        return bad
    x, c = replay(rec, region, way), m["start_checks"][0]
    n = len(x["phase"])
    ok(not seg[:r].any() and (seg[r:] == 1).all() and not act[:r].any() and act[r:r + n].all() and not act[r + n:].any(), "第二段或移位的步")
    ok(abs(c["dist"] - x["dist"]) < 1e-12 and c["repositioned"] == x["moved"] == c["outside"] and abs(c["threshold"] - x["threshold"]) < 1e-12, "离起始区域的距离，或该不该移位")
    ok(np.array_equal(ph[r:r + n], x["phase"]) and x["ended"] == x["moved"], "移位每一步的相")
    if bad:
        return bad
    if n:
        ok([int((x["phase"] == i).sum()) for i in range(4)] == [c["phase_steps"][p] for p in PHASES] and c["steps"] == n and abs(c["dist_after"] - np.linalg.norm(rec["state_eef_pos"][r + n] - region["pos_mean"])) < 1e-12, "各相步数或移位后的距离")
        sent = rec["action_cmd"][r:r + n] * np.r_[[SPEED] * 3, [TURN] * 3, 1]
        gap, tiny = np.abs(sent - x["cmd"]), x["changed"] & (x["base"] < 1e-9) if way == "release" else np.zeros(n, bool)
        gap[tiny, 3:6] = np.abs(np.linalg.norm(sent[tiny, 3:6], axis=1, keepdims=True) - TINY)      # 原来的转动小到只剩舍入误差：转轴没有意义，只核大小是 1e−6
        ok(gap.max() < 1e-9, f"移位的命令与从 State 重算的差 {gap.max():.1e}")
        capped = np.isin(x["phase"], CAPPED_PHASES)
        if WAYS[way] is not None:
            ok((np.linalg.norm(rec["action_cmd"][r:r + n][capped, 3:6], axis=1) * TURN <= max(WAYS[way], TINY) + 1e-12).all(), "平移、下降的转动超过上限")
        if way == "release" and capped.any():
            ok(release_gap(rec, r, capped).max() < 1e-5, f"松开时控制器的朝向目标与它读到的末端朝向差 {release_gap(rec, r, capped).max():.1e} 弧度")
    r2 = first_run(rec["pred2"][r + n:][:FIRST_MAX], 10)
    r2 = None if r2 is None else r + n + r2
    ok(m["r2"] == r2 and T == (r2 or r + n + FIRST_MAX) and m["finish"] == ("timeout" if r2 is None else "plan_complete"), "第二件事报完成的步或总步数")
    return bad


def release_gap(rec, r, capped):
    """松开的那些步，第 0 个子步里控制器的朝向目标与它读到的末端朝向之间的角。"""
    t = r + np.flatnonzero(capped)
    return turn_of(rec["jam_goal_ori"][SUB * t], rec["jam_ee_ori"][SUB * t]) if "jam_goal_ori" in rec else turn_of(rec["cap_goal_ori"][t], rec["cap_ee_ori"][t])


def against(new, old, region):
    """候选与原样（同种子、同起点）：第一条被改动的命令之前逐位相同；从没改动过的整条相同。→ {n 比了几步, whole 整条都比了, diff 不同的项}。"""
    m, o, way = new["meta"], old["meta"], new["meta"]["way"]
    d = [k for k in ("seed", "start", "start_desc") if m[k] != o[k]]
    x = None if o["r"] is None else replay(old, region, way)
    c = None if x is None or not x["changed"].any() else int(np.argmax(x["changed"]))
    # 用"原样"的状态算，原样发的就是没改动的命令；到第一条要改的为止，两边状态相同，所以相和角度也相同
    n = o["steps"] if c is None else o["r"] + c
    if c is None:
        d += [f"meta.{k}" for k in META if m[k] != o[k]] + ([] if len(new["action_cmd"]) == n else ["总步数"])
    else:
        y = replay(new, region, way)
        d += [] if m["r"] == o["r"] and y["changed"].any() and int(np.argmax(y["changed"])) == c else ["第一条被改动的步"]
        d += [] if len(new["action_cmd"]) > n and not hs.same(new["action_cmd"][n:n + 1], old["action_cmd"][n:n + 1]) else ["该改动的那一步没有变"]
    return {"n": n, "whole": c is None, "diff": d + hs.prefix_diff(new, old, n, hs.CHAIN_KEYS)}


def same_as_old(new, old):
    """新入口的"原样"与正式批旧记录：旧记录的全部数组和 meta（除提交号、批次、耗时）逐位相同 → 不同的项。"""
    keys = [k for k in old if k != "meta" and not k.startswith("contact_")]
    T = len(old["contact_mask"])
    d = [k for k in keys if k not in new or not hs.same(new[k], old[k])] + ([] if len(new["contact_mask"]) == T and hs.contacts(new, T) == hs.contacts(old, T) else ["接触"])
    skip = (*js.SKIP_META, "group", "file")
    return d + [f"meta.{k}" for k in old["meta"] if k not in skip and new["meta"].get(k) != old["meta"][k]]


# ======================================================================
# 每个回合一行
# ======================================================================
def basic(rec, region):
    """两批共用的：到没到位、移位几步、做没做成、命令改没改、第一件事有没有被移位碰坏、手歪几度。"""
    m = rec["meta"]
    row = {k: m[k] for k in ("first", "way", "episode", "start", "seed", "r", "r2", "steps", "finish", "success", "strict", "end_pred")}
    row.update(handed=m["r"] is not None, moved=False, arrived=None, stuck=False, n=0, changed=0, broke=False)
    if m["r"] is None:
        return row
    r, c, x = m["r"], m["start_checks"][0], replay(rec, region, m["way"])
    n = len(x["phase"])
    tilt = np.degrees(np.linalg.norm(quat_turn(region["quat_mean_xyzw"], rec["state_eef_quat"][r:r + n + 1]), axis=1))
    after = c["dist_after"] if c["repositioned"] else c["dist"]
    return dict(row, moved=c["repositioned"], arrived=bool(after <= c["threshold"]), stuck=bool(after > c["threshold"]), after=after, n=n, changed=int(x["changed"].sum()), over=int(((x["base"] > WAYS["cap3"]) & np.isin(x["phase"], CAPPED_PHASES)).sum()),
                broke=bool(rec["pred"][r - 1] and not rec["pred"][r + n - 1]), first_after=bool(rec["pred"][r + n - 1]), tilt=float(tilt.max()), tilt_end=float(tilt[-1]))


def first_row(rec, region, geom):
    """首批一行：再加肘、关节 6、碰撞，都从逐子步记录算，只看移位那一段。"""
    row, m = basic(rec, region), rec["meta"]
    r, n = m["r"], row["n"]
    j = js.row_of(rec, geom, region)
    a, b = SUB * r, SUB * (r + n)
    out = rec["jam_q"][:, 3] > geom["q_star"]                       # 第 i 个 = 子步 i 开始时
    out = np.r_[out, rec["flat"][-1, 4] > geom["q_star"]]
    k_of = lambda i: (int(i) - a - 1) // SUB + 1                    # 第 i 个角度是子步 i − 1 积分之后的，算在移位第几步
    back = np.flatnonzero(out[a:b] & ~out[a + 1:b + 1]) + a + 1
    phase = np.repeat(rec["phase"], SUB)
    turn = np.flatnonzero(~out[a:b] & out[a + 1:b + 1] & (phase[a:b] == 3)) + a + 1
    joints = [str(x) for x in rec["jam_joints"]]
    s = rec["jam_limit_sub"]
    lim = {}
    for name, side in (("low", -1), ("high", 1)):
        hit = (s >= a) & (s < b) & (rec["jam_limit_joint"] == joints.index("robot0_joint6")) & (rec["jam_limit_side"] == side) & (rec["jam_limit_force"] > 0)
        lim[name] = {"subs": int(hit.sum()), "max": float(rec["jam_limit_force"][hit].max()) if hit.any() else 0.0}
    con = {k: v["max"] for k, v in j["move"]["contact"].items() if k in js.KINDS and v["max"] is not None}
    return dict(row, out_r=bool(out[a]), back=[k_of(i) for i in back], back_phase=[PHASES[int(phase[i - 1])] for i in back], out_end=bool(out[b]), turn_out=len(turn), joint6=lim, q6_min=float(rec["jam_q"][a:b, 5].min()) if n else None,
                limit4=j["move"]["limit4"]["active"], collision=j["move"]["collision"], crash=con)


def formal_row(rec, region, geom):
    """正式批一行：再加关节 4、6 的限位反力最大值，可动部分碰了什么、最大多少牛，只看移位那一段。"""
    row, m = basic(rec, region), rec["meta"]
    if m["r"] is None or not row["moved"]:
        return row
    r, n = m["r"], row["n"]
    names, crash = [str(b) for b in rec["cap_bodies"]], {}
    for t, (x, y), f in zip(rec["cap_contact_step"], rec["cap_contact_body"], rec["cap_contact_force"]):
        if r <= t < r + n:
            k = js.kind_of(names[x], names[y])
            if k in js.KINDS:
                crash[k] = max(crash.get(k, 0.0), float(f))
    q4 = np.r_[rec["cap_q"][:, 3], rec["flat"][-1, 4]]
    return dict(row, limit=rec["cap_limit"][r:r + n].max(0).tolist(), crash=crash, out_r=bool(q4[r] > geom["q_star"]), out_end=bool(q4[r + n] > geom["q_star"]))


# ======================================================================
# 首批：选谁
# ======================================================================
def choose(rows, stuck):
    """stuck：旧记录里卡住的 17 个编号。→ {每个候选的救回、弄坏、合格, chosen, why}。"""
    out = {}
    for w in CANDIDATES:
        x = {r["episode"]: r for r in rows if r["way"] == w}
        saved = [e for e in stuck if x[e]["arrived"] and x[e]["success"]]
        broken = sorted(e for e in x if e not in stuck and not (x[e]["arrived"] and x[e]["success"]))
        assert len(x) == STUCK_N + OK_N and len(stuck) == STUCK_N
        out[w] = {"saved": saved, "broken": broken, "ok": len(saved) >= NEED_SAVED and len(broken) <= MAX_BROKEN, "net": len(saved) - len(broken)}
    good = [w for w in CANDIDATES if out[w]["ok"]]
    if not good:
        pick, why = None, "两个都不合格：停"
    elif len(good) == 1:
        pick, why = good[0], f"只有{NAMES[good[0]]}合格"
    else:
        more = out["release"]["net"] - out["cap3"]["net"]
        pick = "release" if more >= BY else "cap3"
        why = f"两个都合格；“救回 − 弄坏”松开比封顶多 {more} 个，{'到了' if more >= BY else '不到'} {BY} 个，选{NAMES[pick]}"
    return {**out, "chosen": pick, "why": why}


# ======================================================================
# 正式批：配对、判据
# ======================================================================
def pairs(rows, chosen):
    """→ {第一件事: {start, x（新）, y（原）, episode}}，按编号对齐。"""
    out = {}
    for k in (D_CHAIN, *OTHERS):
        a, b = ({r["episode"]: r for r in rows if r["first"] == k and r["way"] == w} for w in (chosen, "as_is"))
        assert a.keys() == b.keys() and a and all(a[e]["seed"] == b[e]["seed"] for e in a), k
        e = sorted(a)
        out[k] = {"episode": e, "start": np.array([a[i]["start"] for i in e]), "x": np.array([a[i]["success"] for i in e], int), "y": np.array([b[i]["success"] for i in e], int)}
    return out


def tests(P):
    """两条判据。第 1 条整簇重抽 50 个起点；第 2 条在 9 条链里各自重抽 50 个起点再合起来。都从 default_rng(20261229) 重新开始。"""
    d = P[D_CHAIN]["x"] - P[D_CHAIN]["y"]
    tot = np.array([d[P[D_CHAIN]["start"] == s].sum() for s in range(STARTS)])
    cnt = np.array([(P[D_CHAIN]["start"] == s).sum() for s in range(STARTS)])
    pick = np.random.default_rng(CI_SEED).integers(0, STARTS, (DRAWS, STARTS))
    ci = lambda v: [float(q) for q in np.quantile(v, [0.025, 0.975])]
    wl = lambda d: (int((d > 0).sum()), int((d < 0).sum()))
    one = {"n": len(d), "win": wl(d)[0], "lose": wl(d)[1], "diff": float(Fraction(int(d.sum()), len(d))), "ci": ci(tot[pick].sum(1) / cnt[pick].sum(1)), "p_mcnemar": mcnemar_exact(*wl(d)) if d.any() else None}
    sign = np.random.default_rng(CI_SEED).integers(0, 2, (DRAWS, STARTS)) * 2 - 1
    one["p_flip"] = float((1 + np.sum(np.abs(sign @ tot) >= abs(tot.sum()))) / (DRAWS + 1)) if d.any() else None
    one["passed"] = one["ci"][0] > 0
    rng, total, n, every = np.random.default_rng(CI_SEED), np.zeros(DRAWS), 0, []
    for k in OTHERS:
        v = P[k]["x"] - P[k]["y"]
        by = np.array([v[P[k]["start"] == s].sum() for s in range(STARTS)])      # 每个起点一个回合
        total += by[rng.integers(0, STARTS, (DRAWS, STARTS))].sum(1)
        n, every = n + len(v), [*every, *v]
    v = np.array(every)
    two = {"n": n, "win": wl(v)[0], "lose": wl(v)[1], "diff": float(Fraction(int(v.sum()), n)), "ci": ci(total / n), "p_mcnemar": mcnemar_exact(*wl(v)) if v.any() else None}
    two["passed"] = 100 * two["ci"][0] > MARGIN
    return {"D": one, "others": two}


def predictions(first=None, pick=None, formal=None, T=None):
    """Claude 1～5、Astra 1～3。首批的只要 first、pick；正式批的没跑就是不可判。"""
    say = lambda ok: "不可判" if ok is None else "成立" if ok else "不成立"
    s, b = (len(pick["cap3"][k]) for k in ("saved", "broken"))
    turn = sum(r["turn_out"] > 0 for r in first if r["episode"] in pick[r["way"]]["saved"])
    out = [("Claude 1", "封顶 3 度，救回 ≥ 13 个", s, say(s >= 13)), ("Claude 2", "封顶 3 度，弄坏 ≤ 1 个", b, say(b <= 1)), ("Claude 3", "两个候选救回的回合里，转向那一相又越到外侧的，合计 0 个", turn, say(turn == 0))]
    late = [("Claude 4", "正式批 #4 那条链，差值在 +4～+12 个百分点之间，第 1 条判据通过"), ("Claude 5", "其余 9 条链，原样的卡住一半以上出在 #2；第 2 条判据通过"), ("Astra 2", "#4 那条链整串做成的差值为正"), ("Astra 3", "其余 9 条合起来，点估计高于 −3 个百分点")]
    if T is None:
        rest = [(*x, "正式批没跑", "不可判") for x in late]
    else:
        d, o = (Fraction(T[k]["win"] - T[k]["lose"], T[k]["n"]) for k in ("D", "others"))
        jam = {k: sum(r["stuck"] for r in formal if r["way"] == "as_is" and r["first"] == k) for k in OTHERS}
        most = None if not sum(jam.values()) else 2 * jam[STUCK_LIKELY] >= sum(jam.values())
        both = False if most is False or not T["others"]["passed"] else most
        vals = [(f"{pts(d)}，判据{'通过' if T['D']['passed'] else '没过'}", Fraction(4, 100) <= d <= Fraction(12, 100) and T["D"]["passed"]), (f"原样卡住 {sum(jam.values())} 个，#2 占 {jam[STUCK_LIKELY]} 个；判据{'通过' if T['others']['passed'] else '没过'}", both), (pts(d), d > 0), (pts(o), o > Fraction(MARGIN, 100))]
        rest = [(*x, t, say(v)) for x, (t, v) in zip(late, vals)]
    a1 = ("Astra 1", "封顶 3 度，首批救回 ≥ 10 个，弄坏 ≤ 3 个", f"救回 {s}，弄坏 {b}", say(s >= 10 and b <= 3))
    return [*out, *rest[:2], a1, *rest[2:]]


# ======================================================================
# 报表
# ======================================================================
def first_lines(rows, old, pick, splits, compare):
    """rows：334 行；old：{编号: 旧记录的一行}；splits：没救回的末步力矩；compare：每个候选逐位相同的个数。"""
    T, out = hs.table, ["## 选谁", ""]
    out += T(["候选", f"救回（17 个里，要 ≥ {NEED_SAVED}）", f"弄坏（150 个里，要 ≤ {MAX_BROKEN}）", "救回 − 弄坏", "合格"], [[NAMES[w], len(pick[w]["saved"]), f"{len(pick[w]['broken'])}" + (f"（{pick[w]['broken']}）" if pick[w]["broken"] else ""), pick[w]["net"], "是" if pick[w]["ok"] else "**否**"] for w in CANDIDATES])
    out += [f"**{pick['why']}。**", "", "这 167 回合就是发现问题的那一批，只用来选，不当成功率的提升。", ""]
    yes = lambda v: "是" if v else "否"
    for w in CANDIDATES:
        x = {r["episode"]: r for r in rows if r["way"] == w}
        S = [x[e] for e in sorted(x) if old[e]["stuck"]]
        back = lambda r: "没出去过" if not r["out_r"] and not r["back"] and not r["out_end"] else "没回来" if r["out_end"] else f"{r['back'][-1]}（{r['back_phase'][-1]}）"
        six = lambda r: "，".join(f"{n} {r['joint6'][k]['max']:.1f} 牛·米 / {r['joint6'][k]['subs']} 子步" for k, n in (("low", "下限"), ("high", "上限")) if r["joint6"][k]["subs"]) or "没碰"
        out += [f"## 卡住的 17 个，{NAMES[w]}", "", *T(["编号", "到位", "移位后离起始区域（厘米）", "移位几步（原来）", "交接时肘在外侧", "第几步回到内侧", "转向时又越到外侧", "关节 6 的限位", "关节 6 最小（弧度）", "手最多歪几度", "移完手歪几度", "第二件事做成", "整条链做成"],
                [[r["episode"], yes(r["arrived"]), f"{100 * r['after']:.1f}", f"{r['n']}（{old[r['episode']]['n']}）", yes(r["out_r"]), back(r), r["turn_out"] or "没有", six(r), f"{r['q6_min']:.2f}", f"{r['tilt']:.0f}", f"{r['tilt_end']:.0f}", yes(r["end_pred"][1]), "是" if r["success"] else "**否**"] for r in S])]
        if splits.get(w):
            out += ["没救回的，移位末步第 0 个子步关节 4 上的力矩（牛·米，正 = 往上限推）：", "", *T(["编号", "位置项", "朝向项", "零空间项", "重力、科氏补偿", "四项和与记录的请求力矩之差（各关节最大）", "限位反力", "关节 6：位置 / 朝向 / 请求"], [[e, *(f"{v:+.1f}" for v in s["joint4"]), f"{s['gap']:.1e}", f"{s['limit4']:.1f}", " / ".join(f"{v:+.1f}" for v in s["joint6"])] for e, s in splits[w].items()])]
    out += ["## 原来到位的 150 个", ""]
    body = []
    for w in CANDIDATES:
        g = [r for r in rows if r["way"] == w and not old[r["episode"]]["stuck"]]
        dn = [r["n"] - old[r["episode"]]["n"] for r in g if r["changed"]]
        c36 = [r for r in g if old[r["episode"]].get("collision") is not None]
        body.append([NAMES[w], compare[w]["whole_ok"], sum(r["arrived"] for r in g), sum(r["success"] for r in g), hs.spread(dn, "{:+.0f}"), sum(r["first_after"] for r in g), sum(r["turn_out"] > 0 for r in g), hs.spread([r["tilt"] for r in g]), f"{sum(r['collision'] > 0 for r in c36)} / {sum(old[r['episode']]['collision'] > 0 for r in c36)}（共 {len(c36)}）",
                     f"{max([max(r['crash'].values(), default=0) for r in c36], default=0):.0f} / {max([old[r['episode']]['crash_max'] for r in c36], default=0):.0f}", sum(r["joint6"]["low"]["subs"] > 0 for r in g)])
    out += T(["候选", "整条逐位相同", "到位", "做成", "改动过的：移位步数差，中位（范围）", "移完碗还在抽屉里", "转向时越到外侧", "手最多歪几度，中位（范围）", "移位中碰过东西：新 / 旧", "最大碰撞力（牛）：新 / 旧", "关节 6 顶过下限"], body)
    return out


def formal_lines(rows, chosen, T, P):
    t = hs.table
    num = lambda v: "—" if v is None else f"{v:.3g}"
    ci = lambda v: f"{pts(v[0])}～{pts(v[1])}"
    out = ["## 两条判据（新 − 原，整条链做成，百分点）", ""]
    out += t(["", "配对", "差", "95% 区间", "只有新的做成 / 只有原样做成", "McNemar", "按起点整簇翻转", "判据", "结果"],
             [["#4 碗放进上层抽屉 → 开炉子", T["D"]["n"], pts(T["D"]["diff"]), ci(T["D"]["ci"]), f"{T['D']['win']} / {T['D']['lose']}", num(T["D"]["p_mcnemar"]), num(T["D"]["p_flip"]), "下界 > 0", "过" if T["D"]["passed"] else "**没过**"],
              ["其余 9 条合起来", T["others"]["n"], pts(T["others"]["diff"]), ci(T["others"]["ci"]), f"{T['others']['win']} / {T['others']['lose']}", num(T["others"]["p_mcnemar"]), "—", f"下界 > {MARGIN}", "过" if T["others"]["passed"] else "**没过**"]])
    out += ["第 2 条说的是 9 条链的平均，某一条变差可能被盖住，所以下面逐链列。这一批过了也不自动改默认的移位器。", "", "## 逐链", ""]
    body, more = [], []
    for k in (D_CHAIN, *OTHERS):
        A, B = ({r["episode"]: r for r in rows if r["first"] == k and r["way"] == w} for w in ("as_is", chosen))
        two = lambda f: f"{sum(f(r) for r in A.values())} / {sum(f(r) for r in B.values())}"
        worse, better = [e for e in A if A[e]["success"] and not B[e]["success"]], [e for e in A if B[e]["success"] and not A[e]["success"]]
        body.append([f"#{k} {SHORT[k]}", len(A), two(lambda r: r["handed"]), two(lambda r: r["moved"]), two(lambda r: r["moved"] and r["arrived"]), two(lambda r: r["stuck"]), two(lambda r: r["success"]), sum(r["changed"] > 0 for r in B.values()), f"{len(better)} / {len(worse)}", worse or "没有", two(lambda r: r["broke"])])
        lim = lambda X, j, s: [r["limit"][j][s] for r in X.values() if "limit" in r and r["limit"][j][s] > 0]
        cell = lambda v: f"{len(v)}" + (f"（最大 {max(v):.0f}）" if v else "")
        hit = lambda X: "，".join(f"{js.KINDS[q]} {sum(q in r.get('crash', {}) for r in X.values())}（{max(r['crash'][q] for r in X.values() if q in r.get('crash', {})):.0f} 牛）" for q in js.KINDS if any(q in r.get("crash", {}) for r in X.values())) or "没有"
        more.append([f"#{k} {SHORT[k]}", " / ".join(cell(lim(X, 0, 1)) for X in (A, B)), " / ".join(cell(lim(X, 1, 0)) for X in (A, B)), " / ".join(cell(lim(X, 1, 1)) for X in (A, B)), two(lambda r: r.get("out_r", False)), two(lambda r: r.get("out_end", False)), hit(A), hit(B)])
    out += t(["第一件事", "配对", "第一件做成", "移过位", "移位到位", "卡住", "整条做成", "新的里命令被改动过", "胜 / 负", "新增的失败（编号）", "第一件被移位碰坏"], body) + ["每格两个数是“原样 / 新的”。卡住 = 移完离起始区域超过阈值。", "", "移位那一段（原样 / 新的）：", ""]
    out += t(["第一件事", "关节 4 顶过上限（反力，牛·米）", "关节 6 顶过下限", "关节 6 顶过上限", "交接时肘在外侧", "移完肘在外侧", "碰了什么，原样", "碰了什么，新的"], more)
    bad = [[f"#{r['first']} {SHORT[r['first']]}", NAMES[r["way"]], r["episode"], r["n"], f"{100 * r['after']:.1f}", "是" if r["out_end"] else "否", f"{r['tilt_end']:.0f}", "是" if r["success"] else "否"] for r in rows if r["stuck"]]
    return out + ["卡住的逐个列：", "", *(t(["第一件事", "哪一支", "编号", "移位几步", "移完离起始区域（厘米）", "移完肘在外侧", "移完手歪几度", "整条做成"], bad) if bad else ["没有。", ""])]


if __name__ == "__main__":
    a = np.radians(0.0001)
    assert abs(turn_of(np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]), np.eye(3)) - a) < 1e-15
    print("重算自检通过（边界例子见 cap_synth.py）")
