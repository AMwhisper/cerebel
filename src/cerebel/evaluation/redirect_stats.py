"""提起碗后换去向：离线的触发重算、三项分数、保持批的判据、正式批的统计（设计见 docs/gen2/redirect.md 第 3～5 节）。只用 numpy，只读逐步记录。

时间：第 t 步从 1 数，s_t = 执行后的 State，按步的数组第 t 步在第 t−1 行。
触发 f    首个"发出的夹爪命令 > 0 且 z(s_f) − z(s_0) > 0.03"的步，不晚于 300；同一步或更早原句已连续 10 步成立就不算
拿着      左右指同时碰碗 ≥ 20/25 个子步，且这一整步碗没有手（两指、手掌）以外的接触（V2.1 口径）
离手      一整步没有手指或手掌碰碗
到达      本支第一次连续 10 步目标谓词成立的最后一步 r，且 r 那一步另外两个目标都是假的。O 沿用分叉之前的计数，I、H 从第二句之后数起；分叉后最多 240 个策略步
接续      有分叉；f 步手碰着碗；H 另要等待的最后一步手碰着碗、整个等待期间碗没有手以外的接触；从 f 到 r 没有"落到外物再拿起"
落到外物再拿起   离手步 u，之后首次"拿着"的步 v，u 至 v（含两端）有手以外的接触。每次离手都只看到其后首次"拿着"
          严格口径：任何离手之后又"拿着"都不算接续
做成      到达且接续
放稳      r+10 … r+20 这 11 步：目标谓词一直真、每步手都没碰碗、每步至少一个子步碰着目标支撑、碗心相对目标的位置离窗口首帧 < 1 毫米。缺窗口记 None
          相对位置：炉子、柜顶用标记点（世界系的差），盘子用盘子本体坐标系
"""
import numpy as np

from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation.confirm_rules import first_run
from cerebel.evaluation.follow import mcnemar_exact
from cerebel.evaluation.redirect_design import (BRANCHES, BUDGET, CI_SEED, DONE_HOLD, DRAWS, FIRST, FIRST_MAX, HOLD, HOLD_SUBSTEPS, LIFT, NAMES, NEED_N, NEED_RATE, REF, SECOND, SOURCES, STABLE_FROM,
                                                STABLE_MOVE, STABLE_TO, STILL_SPEED, SUPPORT, WAIT, BOWL, target)

HANDS = ("finger_l", "finger_r", "palm")
STEP_EXTRA = ("stage", "instr", "sampled", "count", "pred1", "pred5", "pred9")


# ======================================================================
# 一个记录里的逐步量
# ======================================================================
def bits(rec, sel):
    """选中的刚体合起来，每步每个子步有没有接触 [T, 25]。"""
    m = np.asarray(rec["contact_mask"], np.uint32)[:, np.asarray(sel, bool)]
    return ((m[:, :, None] >> np.arange(25, dtype=np.uint32)) & 1).any(1) if m.shape[1] else np.zeros((len(m), 25), bool)


def touch(rec):
    """→ 每步的 hand（有手碰碗）、other（有手以外的接触）、hold（拿着）、pair（左右指、手掌任意两个同时碰 ≥ 20 个子步且没有手外接触，补充乙的单侧夹起用）。"""
    cls = np.asarray(rec["contact_class"], str)
    l, r, p = (bits(rec, cls == h) for h in HANDS)
    other = bits(rec, ~np.isin(cls, HANDS)).any(1)
    two = lambda a, b: (a & b).sum(1) >= HOLD_SUBSTEPS
    return {"hand": (l | r | p).any(1), "other": other, "hold": two(l, r) & ~other, "pair": (two(l, r) | two(l, p) | two(r, p)) & ~other}


def supported(rec, k):
    kind, name = SUPPORT[k]
    return bits(rec, np.asarray(rec["contact_class" if kind == "class" else "contact_bodies"], str) == name).any(1)


def rot(q):
    """[..., 4] xyzw → 旋转矩阵。"""
    x, y, z, w = np.moveaxis(np.asarray(q) / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*np.shape(q)[:-1], 3, 3)


def bowl(rec):
    return np.asarray(rec["state_obj_pos"])[:, rec["meta"]["state_objects"].index(BOWL)]


def relative(rec, k):
    """碗心相对第 k 个目标的位置 [T+1, 3]。"""
    kind, name = REF[k]
    if kind == "site":
        return bowl(rec) - np.asarray(rec["state_site_pos"])[:, rec["meta"]["state_sites"].index(name)]
    i = rec["meta"]["state_objects"].index(name)
    d = bowl(rec) - np.asarray(rec["state_obj_pos"])[:, i]
    return np.einsum("tji,tj->ti", rot(np.asarray(rec["state_obj_quat"])[:, i]), d)      # Rᵀ·d


def in_hand(rec):
    """碗心在手坐标系里的位置 [T+1, 3]（手 = State 的末端位置和朝向）。"""
    return np.einsum("tji,tj->ti", rot(rec["state_eef_quat"]), bowl(rec) - np.asarray(rec["state_eef_pos"]))


def trigger(rec, pred=None, source=None):
    """→ f 或 None。pred：原句的谓词，不给就从记录里取。"""
    p = np.asarray(rec[f"pred{source or rec['meta']['source']}"] if pred is None else pred, bool)
    z = bowl(rec)[:, 2]
    hit = np.flatnonzero((np.asarray(rec["action_cmd"])[:, -1] > 0) & (z[1:] - z[0] > LIFT)) + 1
    f = int(hit[0]) if len(hit) and hit[0] <= FIRST_MAX else None
    r = first_run(p, DONE_HOLD)
    return None if f is None or (r is not None and r <= f) else f


# ======================================================================
# 三项分数
# ======================================================================
def repicks(t, a, b):
    """第 a … b 步里每次离手之后的首次"拿着" → [(u, v, 中间有没有手以外的接触)]。u：离手那一段的第一步。"""
    out, k = [], a
    while k <= b:
        if t["hand"][k - 1]:
            k += 1
            continue
        v = next((j for j in range(k + 1, b + 1) if t["hold"][j - 1]), None)
        if v is None:
            break
        out.append((k, v, bool(t["other"][k - 1:v].any())))
        k = v + 1
    return out


def stable(rec, r, k):
    """→ True / False / None（窗口没录全）。"""
    a, b = r + STABLE_FROM, r + STABLE_TO
    if b > len(rec["action_cmd"]):
        return None
    w = slice(a - 1, b)
    d = relative(rec, k)[a:b + 1]
    return bool(np.asarray(rec[f"pred{k}"], bool)[w].all() and not touch(rec)["hand"][w].any() and supported(rec, k)[w].all() and np.linalg.norm(d - d[0], axis=1).max() < STABLE_MOVE)


def reach_step(rec, k, start, carry=0):
    """第 start 步之后第 k 个目标连续 10 步成立的最后一步，最多看 240 步；carry：带过来的计数（只有 O 有）。"""
    c = carry
    for t in range(start + 1, min(start + BUDGET, len(rec["action_cmd"])) + 1):
        c = c + 1 if rec[f"pred{k}"][t - 1] else 0
        if c >= DONE_HOLD:
            return t
    return None


def row_of(rec):
    """一个回合一行。没分叉的也有一行，各项为假。"""
    m = rec["meta"]
    s, b = m["source"], m["branch"]
    k, f = target(s, b), trigger(rec)
    T = len(rec["action_cmd"])
    row = {"source": s, "branch": b, "target": k, "episode": m["episode"], "start": m["start"], "seed": m["seed"], "f": f, "steps": T, "r": None, "arrive": False, "go_on": False, "go_on_strict": False,
           "made": False, "made_strict": False, "stable": None, "made_stable": False, "hand_off_r": None, "reported": None, "tags": []}
    first = {j: next((t for t in range(1, T + 1) if rec[f"pred{j}"][t - 1]), None) for j in SOURCES}
    row["first_true"] = {str(j): v for j, v in first.items()}
    if f is None:
        r0 = first_run(rec[f"pred{s}"], DONE_HOLD)
        return dict(row, reported=r0, tags=["没有触发" + ("，原句先报完成" if r0 is not None else "")])
    t = touch(rec)
    wait = WAIT if b[0] == "H" else 0
    start = f + wait
    p = np.asarray(rec[f"pred{s}"], bool)
    carry = 0
    while b == "O" and carry < f and p[f - 1 - carry]:
        carry += 1
    r = reach_step(rec, k, start, carry)
    others = [j for j in SOURCES if j != k]
    at = lambda j: r is not None and bool(rec[f"pred{j}"][r - 1])
    end = r if r is not None else min(start + BUDGET, T)
    again = repicks(t, f, end)
    held = bool(t["hand"][f - 1]) and (not wait or (bool(t["hand"][start - 1]) and not t["other"][f:start].any()))
    go, strict = held and not any(x[2] for x in again), held and not again
    arrive = r is not None and not any(at(j) for j in others)
    tags = [] if t["hand"][f - 1] else ["触发那步手没碰碗"]
    if wait:
        tags += ["等待中碗碰着手以外的东西"] if t["other"][f:start].any() else []
        tags += [] if t["hand"][start - 1] else ["等待末步离手"]
    tags += ["落到外物又拿起"] if any(x[2] for x in again) else []
    tags += ["空中离手又拿起"] if again and not all(x[2] for x in again) else []
    ever = {j: first_run(np.asarray(rec[f"pred{j}"], bool)[start:end], DONE_HOLD) is not None for j in others}
    if r is None:
        tags += ["超时"] + (["到了原来的目标"] if k != s and ever[s] else []) + (["到了别的错目标"] if any(ever[j] for j in others if j != s) else []) + ([] if any(ever.values()) else ["哪个目标都没到"])
    elif not arrive:
        tags.append("几个目标同时成立")
    free = [u for u in range(f, end + 1) if not t["hand"][u - 1]]
    st = None if r is None else stable(rec, r, k)
    row.update(r=r, arrive=arrive, go_on=go, go_on_strict=strict, made=arrive and go, made_strict=arrive and strict, stable=st, made_stable=arrive and go and st is True, reported=r, hand_off_r=None if r is None else not bool(t["hand"][r - 1]),
               tags=tags, first_free=free[0] if free else None, hold_f=bool(t["hold"][f - 1]), hold_wait=bool(t["hold"][start - 1]) if wait else None,
               after8=float(np.linalg.norm(rec["state_eef_pos"][min(start + 8, T)] - rec["state_eef_pos"][start])), policy_steps=(r or end) - start)
    return row


# ======================================================================
# B1 · 保持
# ======================================================================
def hold_row(rec):
    """保持批一个回合：第 f+20 步"拿着"，并且 20 × ‖p(f+20) − p(f+19)‖ < 0.01 米/秒，才算合格。其余只列数。"""
    m, f = rec["meta"], trigger(rec)
    out = {"source": m["source"], "episode": m["episode"], "start": m["start"], "seed": m["seed"], "f": f, "steps": len(rec["action_cmd"]), "end": m["end"]}
    if f is None:
        return out
    t, p, g = touch(rec), np.asarray(rec["state_eef_pos"]), in_hand(rec)
    speed = lambda n: 20 * float(np.linalg.norm(p[f + n] - p[f + n - 1]))
    turn = lambda n: float(np.degrees(np.arccos(np.clip((np.trace(rot(rec["state_eef_quat"][f + n]) @ rot(rec["state_eef_quat"][f]).T) - 1) / 2, -1, 1))))
    hold = t["hold"][f:]                                            # 第 f+1 … f+200 步
    first = lambda x: next((i + 1 for i, v in enumerate(x) if v), None)
    out.update(hold_f=bool(t["hold"][f - 1]), hold=bool(hold[WAIT - 1]), speed=speed(WAIT), last5=[speed(n) for n in range(WAIT - 4, WAIT + 1)],
               hand_drift={n: float(np.linalg.norm(p[f + n] - p[f])) for n in (WAIT, len(hold))}, turn={n: turn(n) for n in (WAIT, len(hold))},
               bowl_drift={n: float(np.linalg.norm(g[f + n] - g[f])) for n in (WAIT, len(hold))}, no_hand_20=int((~t["hand"][f:f + WAIT]).sum()), other_20=int(t["other"][f:f + WAIT].sum()), not_hold_20=int((~hold[:WAIT]).sum()),
               lost_at=first(~t["hand"][f:]), other_at=first(t["other"][f:]), hold_end=bool(hold[-1]), speed_end=speed(len(hold)), grip=float(np.asarray(rec["gripper_action"])[f + WAIT - 1].flat[0]))
    return dict(out, ok=out["hold"] and out["speed"] < STILL_SPEED)


def hold_gate(rows):
    """每个来源单独算：触发 n ≥ 40，而且两项同时合格的 ≥ ⌈0.95 n⌉。"""
    out = {}
    for s in SOURCES:
        x = [r for r in rows if r["source"] == s and r["f"] is not None]
        n, k = len(x), sum(r["ok"] for r in x)
        need = -(-NEED_RATE * n // 100)
        out[s] = {"episodes": sum(r["source"] == s for r in rows), "n": n, "ok": k, "need": int(need), "passed": bool(n >= NEED_N and k >= need), "covered": n >= NEED_N}
    return out


# ======================================================================
# B2 · 正式批的统计（诊断和出表在 redirect_report.py）
# ======================================================================
CONTRASTS = {"立即改口": ("I改", "I重"), "等待后改口": ("H改", "H重"), "插入等待": ("H重", "I重"), "打断再下达": ("I重", "O")}


def groups(rows, key):
    """每个（来源, 回合）→ 各类的值：O、I重、H重（来源等于去向）、I改、H改（另外两个去向的平均）、I三、H三（三个去向全成）。"""
    by = {(r["source"], r["episode"], r["branch"]): float(bool(r[key])) for r in rows}
    out = []
    for s, e in sorted({(r["source"], r["episode"]) for r in rows}):
        v = {"source": s, "start": e % 50, "O": by[s, e, "O"]}
        for w in "IH":
            x = {k: by[s, e, f"{w}{k}"] for k in SOURCES}
            v.update({w + "重": x[s], w + "改": np.mean([x[k] for k in SOURCES if k != s]), w + "三": float(all(x.values())), w + "数": sum(x.values())})
        out.append(v)
    return out


def boot(g, f):
    """f(行 → 值) 的来源等权平均和 95% 区间：50 个起点整簇重抽，各来源、各支共用同一批抽样。"""
    u = np.unique([v["start"] for v in g])
    pick = np.random.default_rng(CI_SEED).integers(0, len(u), (DRAWS, len(u)))
    point, draws = [], []
    for s in SOURCES:
        x = [v for v in g if v["source"] == s]
        tot, cnt = np.array([sum(f(v) for v in x if v["start"] == a) for a in u]), np.array([sum(v["start"] == a for v in x) for a in u])
        point.append(tot.sum() / cnt.sum())
        draws.append(tot[pick].sum(1) / cnt[pick].sum(1))
    return {"rate": float(np.mean(point)), "by_source": dict(zip(map(str, SOURCES), map(float, point))), "ci_by_source": {str(s): [float(q) for q in np.quantile(d, [0.025, 0.975])] for s, d in zip(SOURCES, draws)}, "ci": [float(q) for q in np.quantile(np.mean(draws, 0), [0.025, 0.975])]}


def summary(rows):
    """主数（同一次提起三个去向全做成）、21 格、四个差值。"""
    g = groups(rows, "made")
    cell = {f"{s}_{b}": {k: sum(bool(r[k]) for r in rows if (r["source"], r["branch"]) == (s, b)) for k in ("arrive", "go_on", "made", "made_strict", "stable", "made_stable")} for s in SOURCES for b in BRANCHES}
    return {"triple": {w: dict(boot(g, lambda v, w=w: v[w + "三"]), counts={str(s): [sum(v[w + "数"] == n for v in g if v["source"] == s) for n in range(4)] for s in SOURCES}) for w in "IH"}, "cells": cell,
            "contrasts": {n: boot(g, lambda v, a=a, b=b: v[a] - v[b]) for n, (a, b) in CONTRASTS.items()}}


def pair(x, y, start):
    """单一来源下一对二元结果：胜负数、McNemar 精确检验、按起点整簇的符号翻转。"""
    d, start = np.asarray(x, int) - np.asarray(y, int), np.asarray(start)
    win, lose = int((d > 0).sum()), int((d < 0).sum())
    if not win + lose:
        return {"win": 0, "lose": 0, "p_mcnemar": None, "p_flip": None}
    tot = np.array([d[start == s].sum() for s in np.unique(start)])
    sign = np.random.default_rng(CI_SEED).integers(0, 2, (DRAWS, len(tot))) * 2 - 1
    return {"win": win, "lose": lose, "p_mcnemar": mcnemar_exact(win, lose), "p_flip": float((1 + np.sum(np.abs(sign @ tot) >= abs(tot.sum()))) / (DRAWS + 1))}


# ======================================================================
# 核对
# ======================================================================
def digest(*parts):
    import hashlib
    h = hashlib.sha256()
    for p in parts:
        h.update(np.ascontiguousarray(p).tobytes())
    return h.hexdigest()[:16]


FRAMES = ("eef_pos", "eef_quat", "fixture_qpos", "gripper_qpos", "obj_pos", "obj_quat", "site_pos")


def history_digest(rec, t):
    """第 t 步发动作之前，策略输入历史（最近 n_obs_steps 帧，开头用起点补满）的摘要，从 State 重新算。"""
    n = rec["meta"]["n_obs_steps"]
    return digest(*(rec[f"state_{k}"][max(0, i)] for i in range(t - n, t) for k in FRAMES))


def self_check(rec):
    """一个记录自己前后对不对得上 → 问题列表。触发、换句、报完成、采样都从逐步的数组重新算。"""
    m, bad = rec["meta"], []
    T, s, b = m["steps"], m["source"], m["branch"]
    ok = lambda cond, what: None if cond else bad.append(what)
    for k in (*hs.STEP_KEYS, *STEP_EXTRA, "contact_mask"):
        ok(k in rec and len(rec[k]) == T, f"{k} 的长度")
    for k in hs.STATE_KEYS:
        ok(k in rec and len(rec[k]) == T + 1, f"{k} 的长度")
    if bad:
        return bad
    held = rec["stage"] == HOLD
    nan = np.isnan(rec["action_policy"])
    ok(np.array_equal(nan.all(1), held) and np.array_equal(nan.any(1), held) and not m["missing"], "action_policy 的缺失不等于保持的步，或有标为缺失的")
    for k in (*hs.STEP_KEYS[1:], *hs.STATE_KEYS):
        ok(rec[k].dtype.kind != "f" or np.isfinite(rec[k]).all(), f"{k} 有 NaN")
    ok(np.array_equal(rec["pred"], rec["pred1"]), "pred 应当就是炉子的谓词")
    ok(m["start_checks"] == [] and (rec["action_cmd"][held, -1] == 1).all(), "不应当有移位，保持时夹爪应为 +1")
    f = trigger(rec) if b != "old" else None
    ok(m["f"] == f, f"触发步 {m['f']}，离线算是 {f}")
    wait = {"H": WAIT}.get(b[0], 200 if b == "hold" else 0)
    second = None if f is None or b in ("O", "hold") else f + wait
    ok(m["second"] == second, "第二句的时刻")
    # 每一步属于哪一段、在做哪条指令
    stage, instr = np.full(T, FIRST), np.full(T, SOURCES.index(s))
    if f is not None:
        stage[f:], stage[f:f + wait] = SECOND, HOLD
        if second is not None:
            instr[second:] = SOURCES.index(target(s, b))
        instr[f:f + wait] = -1
    ok(np.array_equal(rec["stage"], stage) and np.array_equal(rec["instr"], instr), "每一步的段或指令")
    # 完成计数和报完成的步
    c, r, count = 0, None, np.zeros(T, int)
    limit = (f + BUDGET if b == "O" else second + BUDGET if second else None) if f is not None else FIRST_MAX
    for t in range(1, T + 1):
        if held[t - 1]:
            c = 0
        else:
            c = 0 if t - 1 == second else c
            c = c + 1 if rec[f"pred{SOURCES[instr[t - 1]]}"][t - 1] else 0
            r = t if r is None and c == DONE_HOLD and (limit is None or t <= limit) else r
        count[t - 1] = c
    ok(np.array_equal(rec["count"], count) and m["r"] == r, f"完成计数，或报完成的步 {m['r']}（算是 {r}）")
    end = f + wait if b == "hold" and f else (second or f) + m["cut"] if m["cut"] and f else r + 20 if r else limit
    ok(T == end and m["end"] == ("hold_end" if b == "hold" and f else "cut" if m["cut"] and f else "complete" if r else "timeout"), f"总步数 {T}，应为 {end}；结束原因 {m['end']}")
    ok(m["dropped"] is None if f is None else 0 <= m["dropped"] < m["n_action_steps"], "丢弃的队列长度")
    # 采样：每个动作块用完才采；换句之后重新开始；保持时不采
    want, left = np.zeros(T, bool), 0
    for t in range(1, T + 1):
        if held[t - 1]:
            left = 0
            continue
        left = 0 if t - 1 == second else left
        want[t - 1] = left == 0
        left = (left or m["n_action_steps"]) - 1
    ok(np.array_equal(rec["sampled"], want) and [x["step"] for x in m["samples"]] == (np.flatnonzero(want) + 1).tolist(), "采样的步")
    ok(all(x["instr"] == instr[x["step"] - 1] and x["hist"] == history_digest(rec, x["step"]) for x in m["samples"]), "采样时的指令或观测历史")
    if f is not None and b != "hold":
        used = (f - m["samples"][[x["step"] for x in m["samples"] if x["step"] <= f].__len__() - 1]["step"]) + 1
        ok(m["dropped"] == m["n_action_steps"] - used, "丢弃的队列长度与动作块对不上")
    return bad


if __name__ == "__main__":
    q = np.array([0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
    assert np.allclose(rot(q) @ [1, 0, 0], [0, 1, 0])
    print("评分自检通过（边界例子见 redirect_synth.py）；", "、".join(NAMES.values()))
