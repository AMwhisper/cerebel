"""小闭环"放碗后换指令"的统计和报表（设计见 docs/gen2/handoff.md 第 5 节，只用 numpy，离线读逐步记录）。

逐步记录 rec（handoff.ChainLog 写的 npz，字典）→ row_of：一个回合一行；各表和配对差都从这些行算。
时间：第 t 步从 1 数，s_t = 第 t 步执行后的 State；r = 第一段报完成的步。
  交接瞬间     第 r+1 步第 0 子步的接触（contact_mask[r] 的最低位）：换指令后的第一条动作还没有起作用。没有下一步的记缺失（None）
  r 步碰过     第 r 步任一子步手指或手掌碰着碗
  接触伴随升高  r+1 … r+20 步里手碰着碗（任一子步）的那些步，碗的高度 z(s_k) − z(s_r) 的最大值（米）；一步都没碰过为 None
  相对水平移动  k = r … 结束，‖(d_k − d_r) 的水平分量‖ 的最大值，d = 碗 − 第一段的目标标记点（米）
  终局不在位    结束时第一段谓词为假；同时列几何上在不在区域内（confirm_rules.inside）、最后一步有没有碰着目标支撑，三项分开
都只描述，不认定是手造成的。

配对差（paired）：同一条链、同一批回合种子，两支 0/1 之差的平均。
  区间   按起点整簇有放回重抽 10,000 次，default_rng(20261226)，2.5% 和 97.5% 分位
  检验   按起点整簇的符号翻转 10,000 次，同一个种子重新开始的随机流；p = (1 + #{|T*| ≥ |T|}) / 10,001，T = 各簇差之和
  McNemar 精确检验只作回合级参照
  一个不一致都没有时不给区间和检验，只写"N 回合里没有不同"
"""
import json

import numpy as np

from cerebel.evaluation import confirm_score as cs
from cerebel.evaluation import place_labels as pl
from cerebel.evaluation.confirm_rules import first_run, inside, rule_b
from cerebel.evaluation.follow import mcnemar_exact
from cerebel.evaluation.handoff_design import ARMS, CHAINS, HOLDS, NAMES, PHASES, REPOSITION, SECOND_HOLD

SEED, DRAWS = 20261226, 10_000
LIFT_STEPS, LIFT, SLIDE = 20, 0.01, 0.02                            # 接触伴随升高看几步、超过多少米另数；相对水平移动超过多少米另数
MAX_STEPS = 300                                                     # 每段的步数上限
HAND = ("无", "只有手掌", "有手指、不是两指同时", "两指同时")
PAIRS = (("b", "p10"), ("b", "p20"), ("p20", "p10"))                # 每条链三组配对差，第一组是主要看的
METRICS = {"success": "主口径（结束时两个目标同时为真）", "strict": "严格口径（另外要第二段报了完成）"}
STEP_KEYS = ("action_policy", "action_cmd", "goal_pos", "goal_ori", "gripper_action", "pred", "pred_obj_pos", "pred_site_pos", "pred_site_mat")
CHAIN_KEYS = ("segment", "actor", "phase", "pred2")                 # 小闭环另加的逐步项（V2.1 的记录没有）
STATE_KEYS = ("flat", *(f"state_{k}" for k in ("obj_pos", "obj_quat", "site_pos", "fixture_qpos", "eef_pos", "eef_quat", "gripper_qpos")))
WHOLE_KEYS = ("gripper_action_start", "fixture_names", "fixture_pos", "fixture_quat")


def load(path):
    with np.load(path) as z:
        rec = {k: z[k] for k in z.files}
    rec["meta"] = json.loads(str(rec["meta"]))
    return rec


# ======================================================================
# 逐位比较
# ======================================================================
def same(a, b):
    """dtype、形状、字节都相同（−0.0 与 0.0 算不同，NaN 与同样的 NaN 算相同）。"""
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def contacts(rec, n):
    """前 n 步的接触，按刚体名 → (类别, 掩码的字节)；这 n 步里从没碰过的刚体不列（两份记录的刚体表可能不同）。"""
    m = np.asarray(rec["contact_mask"])[:n]
    return {str(b): (str(c), m[:, i].tobytes()) for i, (b, c) in enumerate(zip(rec["contact_bodies"], rec["contact_class"])) if m[:, i].any()}


def prefix_diff(a, b, n, extra=()):
    """两份记录前 n 步（动作到第 n 步，State 到 s_n）不同的项的名字。任何一份不够长也算不同。"""
    if min(len(a["action_cmd"]), len(b["action_cmd"])) < n:
        return ["长度不够"]
    bad = [k for k in (*STEP_KEYS, *extra) if not same(a[k][:n], b[k][:n])]
    bad += [k for k in STATE_KEYS if not same(a[k][:n + 1], b[k][:n + 1])]
    bad += [k for k in WHOLE_KEYS if a[k].tolist() != b[k].tolist()]
    return bad + ([] if contacts(a, n) == contacts(b, n) else ["contact"])


def trajectory_diff(a, b):
    """整条轨迹：两份记录里共有的逐步量（State、命令、策略输出、哪一段、谁在动、哪一相）是不是逐位相同。"""
    keys = [k for k in (*STATE_KEYS, *STEP_KEYS, *CHAIN_KEYS) if k in a and k in b]
    return [k for k in keys if not same(a[k], b[k])]


# ======================================================================
# 一个回合一行
# ======================================================================
def self_check(rec, regions=None):
    """一个记录自己前后对不对得上 → 问题列表。报出步、done_hold、移位都从逐步的数组重新算，不看运行时给的数。"""
    m, bad = rec["meta"], []
    T, r = m["steps"], m["r"]
    ok = lambda cond, what: None if cond else bad.append(what)
    for k in (*STEP_KEYS, *CHAIN_KEYS, "contact_mask"):
        ok(k in rec and len(rec[k]) == T, f"{k} 的长度")
    for k in STATE_KEYS:
        ok(k in rec and len(rec[k]) == T + 1, f"{k} 的长度")
    if bad:
        return bad
    seg, act, ph = rec["segment"], rec["actor"], rec["phase"]
    nan = np.isnan(rec["action_policy"])
    ok(np.array_equal(nan.all(1), act == REPOSITION) and np.array_equal(nan.any(1), act == REPOSITION), "action_policy 的缺失不等于移位步")
    for k in (*STEP_KEYS[1:], *STATE_KEYS):
        ok(rec[k].dtype.kind != "f" or np.isfinite(rec[k]).all(), f"{k} 有 NaN")
    ok(not m["missing"], f"标为缺失 {m['missing']}")
    off = {"p10": lambda: cs.predicate_run(rec, 10), "p20": lambda: cs.predicate_run(rec, 20), "b": lambda: rule_b(cs.observe(rec))}[m["arm"]]()
    ok(r == off, f"报出步 {r}，从本记录离线算是 {off}")
    ok(m["holds"] == [HOLDS[m["arm"]], SECOND_HOLD][:len(m["holds"])], "每段的 done_hold")
    ok(m["seeds"] == [m["seed"], m["seed"] + m["offset"]][:len(m["seeds"])], "每段的种子")
    def ending():                                                   # 整链回合结束时的谓词和两种口径，没交接的也核
        ok(m["end_pred"] == [bool(rec["pred"][-1]), bool(rec["pred2"][-1])], "结束时的谓词")
        ok(m["success"] == all(m["end_pred"]) and m["strict"] == (m["success"] and m["r2"] is not None), "成败的口径")
    if r is None:
        ok(T == MAX_STEPS and m["finish"] == "timeout" and not seg.any() and not act.any(), "第一段没报时应当走满 300 步就结束")
        ok(m["r2"] is None and not m["start_checks"], "没交接就不应有第二段")
        if m["second"]:
            ending()
        return bad
    if not m["second"]:
        ok(T == r and m["finish"] == "plan_complete" and not seg.any(), "核对批应当在报出那一步结束")
        return bad
    ok(not seg[:r].any() and (seg[r:] == 1).all(), "segment 应当从第 r+1 步起是第二段")
    c = m["start_checks"][0]
    n = int(np.sum(act == REPOSITION))
    ok(n == (c["steps"] if c["repositioned"] else 0) and (act[r:r + n] == REPOSITION).all(), "移位应当紧接在第 r 步之后、连续")
    ok(np.array_equal(ph >= 0, act == REPOSITION) and (rec["action_cmd"][r:r + n, -1] == -1).all(), "移位步的相或夹爪命令")
    if c["repositioned"]:
        ok([int(np.sum(ph == i)) for i in range(4)] == [c["phase_steps"][p] for p in PHASES], "各相步数")
    if regions is not None:
        mean = np.asarray(regions[CHAINS[m["chain"]][1]]["pos_mean"])
        far = lambda k: float(np.linalg.norm(rec["state_eef_pos"][k] - mean))
        ok(far(r) == c["dist"] and (not c["repositioned"] or far(r + n) == c["dist_after"]), "离起始区域的距离")
        ok(c["outside"] == c["repositioned"], "在起始区域外就应当移位")
    p2 = first_run(rec["pred2"][r + n:], SECOND_HOLD)               # 第二段：移位之后谓词连续 10 步，从 0 数起
    ok(m["r2"] == (None if p2 is None else r + n + p2), f"第二段报完成的步 {m['r2']}")
    ok(T == (m["r2"] if m["r2"] is not None else r + n + MAX_STEPS), "总步数")
    ending()
    return bad


def hand_class(rec, step, sub=0):
    """第 step 步第 sub 子步手与碗的接触 → HAND 之一；没有这一步为 None。"""
    if step > len(rec["contact_mask"]):
        return None
    bit = (rec["contact_mask"][step - 1] >> np.uint32(sub)) & 1
    left, right, palm = (bool(bit[rec["contact_class"] == h].any()) for h in pl.HANDS)
    return HAND[3] if left and right else HAND[2] if left or right else HAND[1] if palm else HAND[0]


def mechanism(rec):
    """换指令那一刻和之后碗怎样（没交接的回合各项为 None，终局三项照给）。"""
    m, r, T = rec["meta"], rec["meta"]["r"], rec["meta"]["steps"]
    c, obs = pl.contact_series(rec, m["site"]), cs.observe(rec)
    out = dict.fromkeys(("contact0", "touch_r", "grip_open_r", "width_r", "pred_r", "lift", "slide", "first_phase", "phase_steps", "repo_steps", "dist", "dist_after"))
    out["end"] = {"pred": bool(rec["pred"][-1]), "inside": bool(inside(obs)[T]), "support": bool(c["support"][-1])}
    if r is None:
        return out
    d, z = obs.d, obs.bowl[:, 2]
    k = np.arange(r + 1, min(r + LIFT_STEPS, T) + 1)
    k = k[c["hand"][k - 1]] if len(k) else k
    chk = m["start_checks"][0] if m["start_checks"] else None
    out.update(contact0=hand_class(rec, r + 1), touch_r=bool(c["hand"][r - 1]), grip_open_r=bool(obs.grip[r - 1] < 0), width_r=float(obs.width[r]),
               pred_r=bool(rec["pred"][r - 1]), lift=float((z[k] - z[r]).max()) if len(k) else None,
               slide=float(np.linalg.norm((d[r:] - d[r])[:, :2], axis=1).max()))
    if chk is not None:
        out["dist"] = chk["dist"]
        if chk["repositioned"]:
            out.update(first_phase=PHASES[int(rec["phase"][r])], phase_steps=chk["phase_steps"], repo_steps=chk["steps"], dist_after=chk["dist_after"])
    return out


def row_of(rec):
    m = rec["meta"]
    where = "第一段" if m["r"] is None else "第二段" if m["r2"] is None else "两段都报了"
    return {**{k: m[k] for k in ("chain", "arm", "episode", "start", "seed", "r", "r2", "steps", "finish", "success", "strict", "end_pred")},
            "where": where, "seconds": m["seconds"], **mechanism(rec)}


# ======================================================================
# 配对差
# ======================================================================
def paired(x, y, start):
    """两支在同一批回合上的 0/1（x − y）→ {n, diff, win, lose, ci, p_flip, p_mcnemar}；没有不一致时后三项为 None。"""
    x, y, start = np.asarray(x, int), np.asarray(y, int), np.asarray(start)
    d = x - y
    win, lose = int(np.sum(d > 0)), int(np.sum(d < 0))
    out = {"n": len(d), "clusters": len(np.unique(start)), "diff": float(d.mean()), "win": win, "lose": lose, "ci": None, "p_flip": None, "p_mcnemar": None}
    if win + lose == 0:
        return out
    u = np.unique(start)
    total, count = np.array([d[start == s].sum() for s in u]), np.array([np.sum(start == s) for s in u])
    pick = np.random.default_rng(SEED).integers(0, len(u), (DRAWS, len(u)))
    out["ci"] = [float(q) for q in np.quantile(total[pick].sum(1) / count[pick].sum(1), [0.025, 0.975])]
    sign = np.random.default_rng(SEED).integers(0, 2, (DRAWS, len(u))) * 2 - 1
    out["p_flip"] = float((1 + np.sum(np.abs(sign @ total) >= abs(total.sum()))) / (DRAWS + 1))
    out["p_mcnemar"] = mcnemar_exact(win, lose)
    return out


def paired_text(p):
    if p["ci"] is None:
        return f"{p['n']} 回合里没有不同"
    pt = lambda v: f"{100 * v:+.1f}"
    return f"{pt(p['diff'])} 个百分点（{pt(p['ci'][0])}～{pt(p['ci'][1])}）"


def paired_row(p):
    """配对差表里的一行：差与 95% 区间、胜负数、不一致率、两个 p。"""
    num = lambda v: "—" if v is None else f"{v:.3g}"
    return [p["chain"], f"{NAMES[p['a']]} − {NAMES[p['b']]}", METRICS[p["metric"]], paired_text(p), f"{p['win']} / {p['lose']}", f"{(p['win'] + p['lose']) / p['n']:.1%}",
            num(p["p_flip"]), num(p["p_mcnemar"])]


def reading(p):
    """设计第 7 节：区间怎么读（只对"乙 − 十步"用）。"""
    if p["ci"] is None:
        return "没有不一致，不报精度，也不据此算样本量"
    if p["ci"][1] < 0:
        return "区间全在 0 以下：乙在闭环里变差，先查原因，不替换现行做法"
    if p["ci"][0] > 0:
        return "区间全在 0 以上：这条链上乙更好（二十步若也赢，只能说晚一点交接有好处）"
    return "区间含 0：没有看出差别，不能写成一样好"


def align(rows, chain, a, b, key):
    """同一条链两支按回合种子对齐 → (x, y, 起点)。两边的回合必须完全一样。"""
    A, B = ({r["seed"]: r for r in rows if r["chain"] == chain and r["arm"] == k} for k in (a, b))
    if A.keys() != B.keys() or not A:
        raise ValueError(f"{chain} 链 {a}、{b} 两支的回合不一样")
    s = sorted(A)
    return [A[i][key] for i in s], [B[i][key] for i in s], [A[i]["start"] for i in s]


def comparisons(rows):
    """每条链三组、两个口径 → [{chain, a, b, metric, …paired}]。"""
    return [{"chain": c, "a": a, "b": b, "metric": k, **paired(*align(rows, c, a, b, k))} for c in CHAINS for a, b in PAIRS for k in METRICS]


def flips(formal, noise):
    """噪声诊断：同样的种子，只换第二段噪声，主口径翻了多少 → {链: {n, only_formal, only_noise}}。"""
    out = {}
    for c in CHAINS:
        A = {r["seed"]: r["success"] for r in formal if r["chain"] == c and r["arm"] == "p10"}
        B = {r["seed"]: r["success"] for r in noise if r["chain"] == c}
        if not B or not B.keys() <= A.keys():
            raise ValueError(f"{c} 链：噪声诊断的回合在正式批里找不到")
        out[c] = {"n": len(B), "only_formal": sum(A[s] and not B[s] for s in B), "only_noise": sum(B[s] and not A[s] for s in B)}
    return out


# ======================================================================
# 预测（设计第 9 节，正式批）
# ======================================================================
def predictions(rows):
    """→ [(谁、第几条, 链, 内容, 数, True / False / None = 不可判)]。"""
    get = lambda c, a: [r for r in rows if r["chain"] == c and r["arm"] == a]
    out = []
    for c in CHAINS:
        d10, d20 = (paired(*align(rows, c, "b", a, "success"))["diff"] * 100 for a in ("p10", "p20"))
        out.append(("Claude 2", c, "乙 − 十步在 −2～+6 个百分点之间", f"{d10:+.1f}", -2 <= round(d10, 9) <= 6))
        n = {a: sum((r["lift"] or 0) > LIFT for r in get(c, a)) for a in ("p10", "b")}
        out.append(("Claude 3", c, "接触伴随升高超过 1 厘米的回合，十步比乙多", f"{n['p10']} 对 {n['b']}", n["p10"] > n["b"]))
        out.append(("Claude 4", c, "乙 − 二十步的绝对值 ≤ 4 个百分点", f"{d20:+.1f}", abs(round(d20, 9)) <= 4))
        hand = {a: [r["contact0"] != HAND[0] for r in get(c, a) if r["contact0"] is not None] for a in ("p10", "b")}
        gap = 100 * (np.mean(hand["p10"]) - np.mean(hand["b"])) if all(hand.values()) else None
        out.append(("Astra 1", c, "交接瞬间手碰着碗的比例，十步比乙高至少 6 个百分点", "—" if gap is None else f"{gap:+.1f}", None if gap is None else bool(round(gap, 9) >= 6)))
        skip = {a: [r["first_phase"] != "lift" for r in get(c, a) if r["first_phase"] is not None] for a in ARMS}
        if c == "D":
            gap = 100 * (np.mean(skip["b"]) - np.mean(skip["p10"])) if skip["b"] and skip["p10"] else None
            out.append(("Astra 2", c, "启动移位的回合里跳过抬升的比例，乙比十步高至少 5 个百分点", "—" if gap is None else f"{gap:+.1f}", None if gap is None else bool(round(gap, 9) >= 5)))
        else:
            out.append(("Astra 2", c, "跳过抬升的比例，三支各自低于 5%", "、".join(f"{NAMES[a]} {np.mean(skip[a]):.1%}" if skip[a] else f"{NAMES[a]} —" for a in ARMS),
                        None if not all(skip.values()) else all(np.mean(v) < 0.05 for v in skip.values())))
        R = {a: {r["seed"]: r["r"] for r in get(c, a) if r["r"] is not None} for a in ARMS}
        both = sorted(set(R["p10"]) & set(R["p20"]) & set(R["b"]))
        med = float(np.median([R["b"][s] - R["p10"][s] for s in both])) if both else None
        out.append(("Astra 3", c, "三支都交接的回合里，r乙 − r十 的中位数在 3～8 步", "—" if med is None else f"{med:g}（{len(both)} 回合）", None if med is None else 3 <= med <= 8))
    return out


# ======================================================================
# 报表
# ======================================================================
def table(head, body):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(str(x) for x in r) + " |" for r in body), ""]


def spread(v, fmt="{:.0f}"):
    """中位数（最小～最大）。"""
    v = [x for x in v if x is not None]
    return "—" if not v else fmt.format(np.median(v)) + "（" + fmt.format(min(v)) + "～" + fmt.format(max(v)) + "）"


def group_name(chain, arm):
    return f"{chain} · {NAMES[arm]}"


def groups(rows):
    return [(c, a, g) for c in CHAINS for a in ARMS if (g := [r for r in rows if r["chain"] == c and r["arm"] == a])]


def after_rows(label, g):
    """"换指令之后碗怎样"的一行：g 是一组已经交接的回合。"""
    lift = [r["lift"] for r in g if r["lift"] is not None]
    slide = [r["slide"] for r in g]
    end = lambda k: sum(not r["end"][k] for r in g)
    cm = lambda v: spread([100 * x for x in v], "{:.2f}")
    return [label, len(g), len(lift), cm(lift), sum(x > LIFT for x in lift), cm(slide), sum(x > SLIDE for x in slide), end("pred"), end("inside"), end("support")]


AFTER_HEAD = ["组", "交接的回合", "r 之后 20 步内手碰过碗", "接触伴随升高，厘米：中位（范围）", "其中 > 1 厘米", "相对水平移动，厘米：中位（范围）", "其中 > 2 厘米",
              "终局第一段谓词为假", "终局几何上在区域外", "终局没碰着目标支撑"]


def report(rows):
    """一批整链回合的各张表（设计第 5 节"并列报告"1～4、6）→ Markdown 的行。"""
    G, out = groups(rows), []
    H = [(c, a, [r for r in g if r["r"] is not None]) for c, a, g in G]
    out += ["### 流程", ""] + table(
        ["链 · 支", "回合", "第一段交接", "第二段报完成", "主口径成功", "严格口径成功", "最后碗不在位（第一段谓词为假）", "报出步 r：中位（范围）", "第二段报完成的步", "总步数"],
        [[group_name(c, a), len(g), sum(r["r"] is not None for r in g), sum(r["r2"] is not None for r in g), sum(r["success"] for r in g), sum(r["strict"] for r in g),
          sum(not r["end"]["pred"] for r in g), spread([r["r"] for r in g]), spread([r["r2"] for r in g]), spread([r["steps"] for r in g])] for c, a, g in G])
    bad = [r for r in rows if r["success"] != r["strict"]]
    out += [f"**两种口径不一致的回合**：{len(bad)} 个" + ("。" if not bad else "：" + "；".join(episode_text(r) for r in bad) + "。"), ""]
    fail = [r for r in rows if not r["success"]]
    out += [f"### 没成功的回合（主口径，{len(fail)} 个）", ""] + table(
        ["回合", "停在", "结束原因", "r", "总步数", "结束时第一段谓词", "碗在区域内", "碰着目标支撑", "结束时第二段谓词"],
        [[episode_text(r), r["where"], r["finish"], r["r"] or "没报", r["steps"], yes(r["end"]["pred"]), yes(r["end"]["inside"]), yes(r["end"]["support"]), yes(r["end_pred"][1])] for r in fail])
    out += ["### 交接瞬间（第 r+1 步第 0 子步）手与碗的接触", ""] + table(
        ["链 · 支", "交接的回合", *HAND, "缺失", "r 步里碰过", "r 步命令是开", "r 步后开度，厘米"],
        [[group_name(c, a), len(g), *(sum(r["contact0"] == h for r in g) for h in HAND), sum(r["contact0"] is None for r in g), sum(r["touch_r"] for r in g),
          sum(r["grip_open_r"] for r in g), spread([100 * r["width_r"] for r in g], "{:.2f}")] for c, a, g in H])
    M = [(c, a, [r for r in g if r["first_phase"] is not None]) for c, a, g in H]
    out += ["### 移位", ""] + table(
        ["链 · 支", "启动移位", *(f"首相 {p}" for p in PHASES), "跳过抬升", "总步数", *(f"{p} 步数" for p in PHASES), "开始时离起始区域，厘米", "结束时，厘米"],
        [[group_name(c, a), len(g), *(sum(r["first_phase"] == p for r in g) for p in PHASES), sum(r["first_phase"] != "lift" for r in g), spread([r["repo_steps"] for r in g]),
          *(spread([r["phase_steps"][p] for r in g]) for p in PHASES), spread([100 * r["dist"] for r in g], "{:.1f}"), spread([100 * r["dist_after"] for r in g], "{:.2f}")] for c, a, g in M])
    out += ["### 换指令之后碗怎样（只描述，不认定是手造成的）", ""] + table(AFTER_HEAD, [after_rows(group_name(c, a), g) for c, a, g in H])
    for what, hit in (("接触伴随升高超过 1 厘米", lambda r: (r["lift"] or 0) > LIFT), ("相对水平移动超过 2 厘米", lambda r: (r["slide"] or 0) > SLIDE)):
        g = [r for r in rows if hit(r)]
        out += [f"**{what}的回合**：{len(g)} 个" + "".join(f"；{episode_text(r)}" for r in g) + "。"]
    out, split = out + [""], []
    for c, a, g in H:
        if a == "p10":
            touch = lambda r: r["contact0"] not in (None, HAND[0])
            split += [after_rows(f"{group_name(c, a)}，交接瞬间手碰着碗", [r for r in g if touch(r)]), after_rows(f"{group_name(c, a)}，没碰着", [r for r in g if not touch(r)]),
                      after_rows(f"{group_name(c, a)}，跳过抬升", [r for r in g if r["first_phase"] not in (None, "lift")]),
                      after_rows(f"{group_name(c, a)}，没跳过", [r for r in g if r["first_phase"] == "lift"])]
    out += ["十步那一支再分开看：", ""] + table(AFTER_HEAD, split)
    B = [r for r in rows if r["arm"] == "b"]
    if B:
        miss, early = [r for r in B if r["r"] is None], [r for r in B if r["pred_r"] is False]
        out += [f"**乙没报的回合**：{len(miss)} 个" + "".join(f"；{episode_text(r)}" for r in miss) + "。",
                f"**乙报时谓词为假的回合**：{len(early)} 个" + "".join(f"；{episode_text(r)}（r = {r['r']}）" for r in early) + "。", ""]
    return out


def yes(v):
    return "真" if v else "假"


def episode_text(r):
    return f"{r['chain']} {NAMES[r['arm']]} 回合 {r['episode']}（种子 {r['seed']}，起点 {r['start']}）"


def formal_report(rows, noise=None):
    """正式批的完整报表：配对差（主口径、严格口径）、并列报告、噪声诊断、预测。齐全和公共前缀由调用方先核。"""
    comp = comparisons(rows)
    out = ["## 配对差", "", "两条链共六组，都是探索性的，逐项报告，不下确证结论。", ""]
    out += table(["链", "比较", "口径", "差（95% 区间）", "胜 / 负", "不一致率", "整簇符号翻转 p", "McNemar p（只作参照）"], [paired_row(p) for p in comp])
    out += [f"- {p['chain']} 链，乙 − 十步（主口径）：{reading(p)}。" for p in comp if (p["a"], p["b"], p["metric"]) == ("b", "p10", "success")] + [""]
    out += ["## 并列报告，不设线", ""] + report(rows)
    if noise is not None:
        out += ["### 噪声诊断（十步，只换第二段噪声）", ""] + table(["链", "回合", "只有正式批成功", "只有换噪声后成功", "翻了的比例"], [
            [c, f["n"], f["only_formal"], f["only_noise"], f"{(f['only_formal'] + f['only_noise']) / f['n']:.1%}"] for c, f in flips(rows, noise).items()])
    out += ["## 预测", ""] + table(["预测", "链", "内容", "数", "判定"], [
        [who, c, what, v, "不可判" if ok is None else "成立" if ok else "不成立"] for who, c, what, v, ok in predictions(rows)])
    return out, comp


def gate(rows, need, rate):
    """基线批的门槛 → {链: {n, handoff, second, rate, passed}}。"""
    out = {}
    for c in CHAINS:
        g = [r for r in rows if r["chain"] == c]
        h = [r for r in g if r["r"] is not None]
        s = sum(r["r2"] is not None for r in h)
        out[c] = {"n": len(g), "handoff": len(h), "second": s, "rate": s / len(h) if h else None, "passed": bool(len(h) >= need and s >= rate * len(h))}
    return out


if __name__ == "__main__":
    p = paired([1] * 100 + [0] * 100, [0] * 200, np.repeat(np.arange(50), 4))
    assert p["diff"] == 0.5 and p["ci"][0] < 0.5 < p["ci"][1] and paired([1, 0], [1, 0], [0, 1])["ci"] is None
    print("小闭环的统计自检通过（手算的例子见 tests/test_handoff.py）")
