"""拿起、停住、等我说放哪儿：离线重算每个回合该怎么走，各项分数，逐位比较（设计见 docs/gen2/pick_wait.md 第 3～6 节）。只用 numpy，只读逐步记录，不导入 runtime。

时间：第 t 步从 1 数，s_t = 执行后的 State，按步的数组第 t 步在第 t−1 行。f 触发、a = f + W 说去向、r 放好报完成、b = r + 60 说开炉子、r₂ 开好报完成。
replay    只看逐步的数组，重新推出 f、三个窗口、a、r、b、r₂、停在哪、为什么 → 与运行时记下的比（self_check）
分数      到达、接续、做成、放稳照抄 B 第 3 节（redirect_stats 的函数），等待改成 W 步
在位      r+41 … r+60：目标谓词一直真，碗心在目标坐标系里相对 r+41 的最大位移 < 1 毫米
整串      最后一步，碗在说的地方，炉子也开着
"""
import numpy as np

from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation.confirm_rules import first_run
from cerebel.evaluation.handoff_design import PHASES
from cerebel.evaluation.pickwait_design import CARRIERS, CODES, LAST, PICK, REST, STAY_FROM, STAY_MOVE, STAY_TO, STOVE
from cerebel.evaluation.redirect_design import BUDGET, DONE_HOLD, FIRST_MAX, SOURCES, TEXT

GRIP_MIN, LIFT_MIN, WINDOW, STOVE_MAX = 0.002, 0.015, 10, 300       # 与 runtime/pickwait.py 各写一份，单元测试核对相同
POS, ROT = 0.05, 0.5                                                # 命令 1.0 对应多少米、弧度
EXTRA = ("stage", "hold", "phase", "instr", "sampled", "count", "pred1", "pred5", "pred9", "pred_stove")
WINDOWS = {"first": "头一窗", "middle": "中途连续 10 步", "last": "末一窗"}


def secure(rec):
    """[T+1]：两指开度 ≥ 2 毫米，并且碗心比起点高出 15 毫米以上。"""
    q, z = np.asarray(rec["state_gripper_qpos"]), rs.bowl(rec)[:, 2]
    return (q[:, 0] - q[:, 1] >= GRIP_MIN) & (z - z[0] > LIFT_MIN)


def replay(rec):
    m, T = rec["meta"], len(rec["action_cmd"])
    W, k, ok = m["wait"], m["target"], secure(rec)
    x = dict.fromkeys(("f", "picked", "window", "said", "r", "second", "r2"))
    x["move"] = 0

    def done(end, finish):
        if end > m["limit"]:
            end, finish = m["limit"], "max_total_steps"
            x.update({n: None for n in ("said", "r", "second", "r2") if x[n] is not None and x[n] > end})
        return dict(x, end=end, finish=finish)
    f = x["f"] = rs.trigger(rec, pred=np.zeros(T, bool))
    if f is None:
        return done(FIRST_MAX, "handback:not_picked")
    unsure = lambda end, w: done(end, f"handback:unsure:{w}") | {"window": w}
    if not ok[f + 1:f + WINDOW + 1].all():
        return unsure(f + WINDOW, "first")
    x["picked"], run = f + WINDOW, 0
    for t in range(f + WINDOW + 1, min(f + W, T) + 1):
        run = 0 if ok[t] else run + 1
        if run == WINDOW:
            return unsure(t, "middle")
    a = f + W
    if not ok[a - WINDOW + 1:a + 1].all():
        return unsure(a, "last")
    x["said"] = a
    r = x["r"] = rs.reach_step(rec, k, a)
    if r is None:
        return done(a + BUDGET, "handback:timeout")
    if not m["then"]:
        return done(r + m["tail"], "plan_complete")
    b = x["second"] = r + REST
    moving = np.asarray(rec["phase"])[b:] >= 0
    n = x["move"] = len(moving) if moving.all() else int(np.argmin(moving))
    r2 = first_run(np.asarray(rec["pred_stove"], bool)[b + n:b + n + STOVE_MAX], DONE_HOLD)
    x["r2"] = None if r2 is None else b + n + r2
    return done(b + n + STOVE_MAX, "handback:timeout") if r2 is None else done(x["r2"] + m["tail"], "plan_complete")


def quat_turn(q0, q):
    """log(R₀Rᵀ)，xyzw 四元数，自己写的一份（运行时用 scipy）。"""
    a, b = np.asarray(q0, float), np.asarray(q, float) * [-1, -1, -1, 1]
    v = a[3] * b[..., :3] + b[..., 3:] * a[:3] + np.cross(np.broadcast_to(a[:3], b[..., :3].shape), b[..., :3])
    w = a[3] * b[..., 3] - (a[:3] * b[..., :3]).sum(-1)
    v = np.where(w[..., None] < 0, -v, v)
    n = np.linalg.norm(v, axis=-1)
    return v * np.where(n > 0, 2 * np.arctan2(n, np.abs(w)) / np.where(n > 0, n, 1), 2.0)[..., None]


def hold_gap(rec):
    """停住的每一步，命令与从 State 重算的差的最大值；夹爪应与停住的方向相同。→ (停住的步数, 最大差)。"""
    h, p, q, cmd = np.asarray(rec["hold"]), np.asarray(rec["state_eef_pos"]), np.asarray(rec["state_eef_quat"]), np.asarray(rec["action_cmd"])
    worst, n, i = 0.0, 0, 0
    while i < len(h):
        if not h[i]:
            i += 1
            continue
        j = i
        while j < len(h) and h[j] == h[i]:
            j += 1
        cut = lambda v, most: v * np.minimum(1, most / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-300))
        want = np.c_[cut(p[i] - p[i:j], POS) / POS, cut(quat_turn(q[i], q[i:j]), ROT) / ROT, np.full(j - i, float(h[i]))]
        worst, n, i = max(worst, float(np.abs(want - cmd[i:j]).max())), n + j - i, j
    return n, worst


def self_check(rec):
    """一个记录自己前后对不对得上 → 问题列表。"""
    m, bad = rec["meta"], []
    T = m["steps"]
    ok = lambda cond, what: None if cond else bad.append(what)
    for k in (*hs.STEP_KEYS, *EXTRA, "contact_mask"):
        ok(k in rec and len(rec[k]) == T, f"{k} 的长度")
    for k in hs.STATE_KEYS:
        ok(k in rec and len(rec[k]) == T + 1, f"{k} 的长度")
    if bad:
        return bad
    x = replay(rec)
    ok((T, m["finish"], m["f"]) == (x["end"], x["finish"], x["f"]), f"停在 {T} 步（{m['finish']}，触发 {m['f']}），离线算是 {x['end']}（{x['finish']}，触发 {x['f']}）")
    ok(m["carrier_text"] == CARRIERS[m["carrier"]], "载体")
    if bad:
        return bad
    # 每一步属于哪一段
    f, a, r, b, r2, n = x["f"], x["said"], x["r"], x["second"], x["r2"], x["move"]
    stage, hold, instr = np.zeros(T, int), np.zeros(T, int), np.full(T, CODES.index(PICK))
    if f:
        hold[f:a or T] = 1
    if a:
        stage[a:], instr[a:] = 1, CODES.index(TEXT[m["target"]])
    if r:
        hold[r:b or T] = -1
    if b:
        stage[b:], instr[b:] = 2, CODES.index(STOVE)
    if r2:
        hold[r2:] = -1
    instr[hold != 0] = -1
    move = np.zeros(T, bool)
    if b:
        move[b:b + n] = True
    ok(np.array_equal(rec["stage"], stage) and np.array_equal(rec["hold"], hold) and np.array_equal(rec["instr"], instr), "每一步的段、停住或指令")
    ok(np.array_equal(rec["phase"] >= 0, move), "移位的步：只能在开炉子之前")
    c = m["start_checks"]
    ok(len(c) == (b is not None) and all(y["instruction"] == STOVE and y["step"] == b for y in c), "起始区域只在说开炉子的那一刻查")
    if n and T > b + n:
        ok(len(c) == 1 and c[0]["repositioned"] and c[0]["steps"] == n and [int(np.sum(rec["phase"] == i)) for i in range(4)] == [c[0]["phase_steps"][p] for p in PHASES], "移位各相的步数")
    policy = (hold == 0) & ~move
    nan = np.isnan(rec["action_policy"])
    ok(np.array_equal(nan.all(1), ~policy) and np.array_equal(nan.any(1), ~policy) and not m["missing"], "action_policy 的缺失不等于停住和移位的步，或有标为缺失的")
    for k in (*hs.STEP_KEYS[1:], *hs.STATE_KEYS):
        ok(rec[k].dtype.kind != "f" or np.isfinite(rec[k]).all(), f"{k} 有 NaN")
    ok(np.array_equal(rec["pred"], rec["pred1"]) and (rec["action_cmd"][move, -1] == -1).all(), "pred 应当就是炉子的谓词；移位时应当张着爪")
    # 完成计数、采样
    count, want, c1, left = np.zeros(T, int), np.zeros(T, bool), 0, 0
    for i in range(T):
        if not policy[i]:
            c1 = left = 0
            continue
        if i and stage[i] != stage[i - 1]:
            c1 = left = 0
        c1 = c1 + 1 if stage[i] and rec["pred_stove" if stage[i] == 2 else f"pred{m['target']}"][i] else 0
        want[i], count[i] = left == 0, c1
        left = (left or m["n_action_steps"]) - 1
    ok(np.array_equal(rec["count"], count), "完成计数")
    ok(np.array_equal(rec["sampled"], want) and [s["step"] for s in m["samples"]] == (np.flatnonzero(want) + 1).tolist(), "采样的步：停住和移位时不采")
    ok(all(s["instr"] == instr[s["step"] - 1] and s["hist"] == rs.history_digest(rec, s["step"]) for s in m["samples"]), "采样时的指令或观测历史")
    # 报过的事
    say = [(x["picked"], "picked", PICK)] if x["picked"] else []
    say += [(r, "done", TEXT[m["target"]])] if r else []
    say += [(r + REST, "ready", TEXT[m["target"]])] if r and T >= r + REST else []
    say += [(r2, "done", STOVE)] if r2 else []
    say += [(T, "handback", {"handback:timeout": STOVE if b else TEXT[m["target"]]}.get(x["finish"], PICK))] if x["finish"].startswith("handback") else []
    got = [(y["step"], y["kind"], y["text"]) for y in m["marks"] if y["kind"] not in ("stalled", "reposition")]
    ok(got == say, f"报过的事 {got}，应为 {say}")
    ok(hold_gap(rec)[1] < 1e-9, "停住的命令与重算的不同")
    return bad


def row_of(rec):
    """一个回合一行。提前停下的也有一行，各项为假。"""
    m, x, t, T = rec["meta"], replay(rec), rs.touch(rec), len(rec["action_cmd"])
    k, f, a, r = m["target"], x["f"], x["said"], x["r"]
    row = {n: m[n] for n in ("carrier", "wait", "target", "episode", "start", "seed", "card", "steps", "finish")} | {n: x[n] for n in ("f", "picked", "window", "said", "r", "second", "move", "r2")}
    row.update(arrive=False, go_on=False, made=False, stable=None, stay=None, stay_free=None, stay_support=None, stay_mm=None, hand_off_r=None, whole=bool(rec[f"pred{k}"][-1] and rec["pred_stove"][-1]) if m["then"] else None, goal_end=bool(rec[f"pred{k}"][-1]), stove_end=bool(rec["pred_stove"][-1]))
    if f is None:
        return row
    e = a or min(T, f + m["wait"])                                  # 停着等的最后一步
    g, table = rs.in_hand(rec), rs.bits(rec, np.asarray(rec["contact_class"], str) == "table").any(1)
    slip = np.linalg.norm(g[f:e + 1] - g[f], axis=1)
    at = lambda n: {"hand": bool(t["hand"][f + n - 1]), "both": bool(t["hold"][f + n - 1])} if f + n <= e else None
    row.update(wait_steps=e - f, at10=at(WINDOW), at_end=at(m["wait"]), slip_end=float(slip[-1]), slip_max=float(slip.max()), table=bool(table[f:e].any()), touched=bool(t["other"][f:e].any()), hold_f=bool(t["hold"][f - 1]))
    if x["window"]:
        row["block"] = {"k": T - f, "both": bool(t["hold"][T - 1]), "hand": bool(t["hand"][T - 1]), "touched": bool(t["other"][f:T].any())}
    if a is None:
        return row
    end = r or min(a + BUDGET, T)
    row["arrive"] = r is not None and not any(rec[f"pred{j}"][r - 1] for j in SOURCES if j != k)
    row["go_on"] = bool(t["hand"][f - 1] and t["hand"][a - 1] and not t["other"][f:a].any() and not any(y[2] for y in rs.repicks(t, f, end)))
    row["made"] = row["arrive"] and row["go_on"]
    if r is None:
        return row
    row.update(stable=rs.stable(rec, r, k), hand_off_r=not bool(t["hand"][r - 1]), close_r=bool(rec["action_cmd"][r - 1, -1] > 0))
    if T >= r + STAY_TO:
        w, d = slice(r + STAY_FROM - 1, r + STAY_TO), rs.relative(rec, k)[r + STAY_FROM:r + STAY_TO + 1]
        mm = float(np.linalg.norm(d - d[0], axis=1).max())
        row.update(stay=bool(np.asarray(rec[f"pred{k}"], bool)[w].all() and mm < STAY_MOVE), stay_mm=1000 * mm, stay_free=not t["hand"][w].any(), stay_support=bool(rs.supported(rec, k)[w].all()))
    if x["second"]:
        c = m["start_checks"][0]
        row["reposition"] = {"dist": c["dist"], "moved": c["repositioned"], "after": c.get("dist_after"), "stuck": bool(c["repositioned"] and c["dist_after"] > c["threshold"])}
    return row


# ======================================================================
# 逐位比较
# ======================================================================
def shared(m, n):
    """前 n 步里的采样：步、输入历史、随机流。"""
    return [(s["step"], s["hist"], s["noise"]) for s in m["samples"] if s["step"] <= n]


def noise(m, a, b=None):
    """第 a 步之后（到第 b 步）每次采样之前的随机流。"""
    return [s["noise"] for s in m["samples"] if s["step"] > a and (b is None or s["step"] <= b)]


def reported(m):
    """放好报完成的步；没有为 None。"""
    return next((y["step"] for y in m["marks"] if y["kind"] == "done"), None)


def against_b2(rec, old):
    """与 B2 的 1_H<去向> 同一编号：到报完成为止逐位相同，没拿起来、超时的比到结束；被拿稳规则拦下的（B2 没有这条规则）比到拦下那一步。→ (比过的步数, 不同的项)。"""
    m, o = rec["meta"], old["meta"]
    blocked = "unsure" in m["finish"]
    r = reported(m)
    n = r or m["steps"]
    d = hs.prefix_diff(rec, old, n, ("sampled", "pred1", "pred5", "pred9"))
    d += [] if (m["seed"], m["f"], m["z0"], m["start"]) == (o["seed"], o["f"], o["z0"], o["start"]) else ["种子、触发、起点高度"]
    d += [] if blocked or r == o["r"] and (r or m["steps"] == o["steps"]) else ["报完成的步或总步数"]
    d += [] if shared(m, n) == shared(o, n) else ["采样时的观测历史或随机流"]
    part = np.where(np.asarray(rec["hold"][:n]) == 1, 1, np.where(np.asarray(rec["stage"][:n]) == 1, 2, 0))
    late = part == 2
    d += [] if np.array_equal(part, old["stage"][:n]) else ["每一步的段"]
    d += [] if np.array_equal(rec["count"][:n][late], old["count"][:n][late]) else ["完成计数"]
    return n, d


def whole_diff(rec, other):
    """两个记录从头到尾逐位相同（第三关）→ (比过的步数, 不同的项)。"""
    m, o, n = rec["meta"], other["meta"], len(rec["action_cmd"])
    d = [] if n == len(other["action_cmd"]) else ["总步数"]
    d += hs.prefix_diff(rec, other, min(n, len(other["action_cmd"])), EXTRA)
    d += [k for k in ("seed", "start", "steps", "finish", "f", "z0", "marks", "samples", "start_checks", "carrier_text", "control") if m[k] != o[k]]
    return n, d


if __name__ == "__main__":
    assert np.allclose(quat_turn([0, 0, np.sin(0.2), np.cos(0.2)], [0, 0, 0, 1]), [0, 0, 0.4]) and LAST == 20
    print("离线推算自检通过（边界例子见 pickwait_synth.py）")
