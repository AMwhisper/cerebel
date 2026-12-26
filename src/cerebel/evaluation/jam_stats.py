"""移位卡住的诊断：清单、核对、时序、末段和各张表（设计见 docs/gen2/reposition_jam.md 第 3、5、7 节；只用 numpy，离线读记录）。

记录 rec = 小闭环的整链逐步记录（handoff.ChainLog）+ 手臂的子步记录（envs/libero/armlog.py，键以 jam_ 开头）。
时间：第 t 步从 1 数，s_t 是执行后的状态；r 是交接那一步，n 是移位的步数。k = t − r：移位第 k 步执行完是 s_(r+k)，交接那一刻是 0，之前是负数。
  子步号 i 从 0 数，属于第 t = i // 25 + 1 步；它读到的角度是这个子步开始时的，所以"越过"算在前一个子步头上
  移位全程    第 r+1 … r+n 步的全部子步
  末段        以 s_(r+n) 的末端位置（State）为中心往回数，始终不到 1 厘米的那一串状态 s_(r+k0) … s_(r+n)；它的子步是第 r+k0+1 … r+n 步的全部子步
几何：q₄* = −(atan(a/d₃) + atan(a/d₅))，a、d₃、d₅ 从 robosuite 的 Panda robot.xml 读，不手填；q₄ > q₄* 叫外侧
接触（kind，按两边的刚体名归类；机器人的刚体认不出来就报错）
  固定安装件（底座、link0、安装架）与环境或彼此的接触不算；两指互碰单列（fingers）；可动部分碰碗单列（bowl）
  碰撞 = 可动部分（link1～link7、法兰、手掌、两指）碰着别的物体、柜子和抽屉、炉子和酒架、桌面、其他（地面等）、机器人自己（含固定安装件）
  法向力：同一个子步里同一对刚体的各个接触点相加
限位只看约束行：有这一行、反力 > 0 分开数。裁剪：7 个关节里任何一个的请求力矩与裁剪后的不同，这个子步就算
"""
import importlib.util
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation.handoff_design import CHAINS, tasks

SUB, NEAR, DT = 25, 0.01, 0.002                                     # 每步的子步数；末段的半径（米）；子步长（秒）
DESIGN = "docs/gen2/reposition_jam.md"
DESIGN_SHA256, DESIGN_BYTES = "88cf0b30187ba21b1ba9b9bf3b1cec3bd862a228103733dfa05719d6f50dad14", 14241
STUCK = (6, 17, 37, 45, 84, 86, 87, 98, 112, 129, 151, 155, 158, 173, 183, 185, 187)      # 应当推出来的清单（任务书给的，只用来核对）
STARTS_ = (1, 5, 6, 8, 12, 17, 23, 29, 33, 34, 35, 36, 37, 45, 48)
N_EPISODES, N_STEPS = 53, 20413
SKIP_META = ("git_commit", "git_dirty", "batch", "seconds")         # 与正式批比时不比的：提交号、批次名、耗时
FRICTION = 0.1                                                      # 手臂关节的干摩擦上限（robosuite 设的 frictionloss，牛·米），只用来核约束力
KINDS = {"object": "别的物体", "cabinet": "柜子和抽屉", "stove_rack": "炉子、酒架", "table": "桌面", "world": "其他（地面等）", "self": "机器人自己"}      # 碰撞的各类
ALL_KINDS = {**KINDS, "bowl": "碗", "fingers": "两指互碰"}


# ======================================================================
# 清单与几何
# ======================================================================
def episode_list(metas):
    """正式批 D 链十步的 {回合: meta} → (卡住的回合, 它们的起点, 清单, 总步数)。"""
    far = lambda m: m["start_checks"][0]["repositioned"] and m["start_checks"][0]["dist_after"] > m["start_checks"][0]["threshold"]
    done = {e: m for e, m in metas.items() if m["r"] is not None}
    stuck = tuple(sorted(e for e, m in done.items() if far(m)))
    starts = tuple(sorted({done[e]["start"] for e in stuck}))
    eps = tuple(sorted(e for e, m in done.items() if m["start"] in starts))
    return stuck, starts, eps, sum(done[e]["steps"] for e in eps)


def jam_tasks(eps):
    """清单 → 正式批里同样的任务（种子、起点、第二段的种子偏移都不变）。"""
    return [t for t in tasks("formal") if t["chain"] == "D" and t["arm"] == "p10" and t["episode"] in eps]


def robot_xml():
    """robosuite 自带的 Panda robot.xml（只找路径，不导入 robosuite）。"""
    return Path(importlib.util.find_spec("robosuite").submodule_search_locations[0]) / "models/assets/robots/panda/robot.xml"


def elbow(xml=None):
    """肘部尺寸和伸到最远的角度：link4、link5 横向偏 a，link3 往下 d₃，link5 往前 d₅。→ {a, d3, d5, l1, l2, q_star}。"""
    pos = {b.get("name"): [float(v) for v in b.get("pos").split()] for b in ElementTree.parse(xml or robot_xml()).iter("body")}
    a, d3, d5 = pos["link4"][0], -pos["link3"][1], pos["link5"][1]
    if pos["link5"][0] != -a or pos["link6"] != [0, 0, 0] or pos["link3"][0] or pos["link3"][2] or min(a, d3, d5) <= 0:
        raise ValueError(f"robot.xml 的肘部不是预想的样子：{pos}")
    return {"a": a, "d3": d3, "d5": d5, "l1": float(np.hypot(a, d3)), "l2": float(np.hypot(a, d5)), "q_star": float(-(np.arctan(a / d3) + np.arctan(a / d5)))}


def reach(q4, g):
    """关节 4 的角度 → 肩到腕的距离 ρ。"""
    return np.sqrt(g["l1"] ** 2 + g["l2"] ** 2 + 2 * g["l1"] * g["l2"] * np.cos(q4 - g["q_star"]))


# ======================================================================
# 接触的归类
# ======================================================================
def part(body):
    """刚体 → fixed（固定安装件）/ arm（可动连杆、法兰）/ palm / finger_l / finger_r；不是机器人的为 None；像机器人却认不出来就报错。"""
    if body in ("robot0_base", "robot0_link0") or body.startswith("mount0_"):
        return "fixed"
    if body in {f"robot0_link{i}" for i in range(1, 8)} | {"robot0_right_hand"}:
        return "arm"
    if body in ("gripper0_right_gripper", "gripper0_eef"):
        return "palm"
    if body in ("gripper0_leftfinger", "gripper0_finger_joint1_tip"):
        return "finger_l"
    if body in ("gripper0_rightfinger", "gripper0_finger_joint2_tip"):
        return "finger_r"
    if body.startswith(("robot", "gripper", "mount")):
        raise ValueError(f"认不出的机器人刚体：{body}")
    return None


def other(body):
    """环境里的刚体归哪一类。"""
    for head, kind in (("akita_black_bowl_1", "bowl"), ("cream_cheese_1", "object"), ("wine_bottle_1", "object"), ("plate_1", "object"), ("wooden_cabinet_1", "cabinet"),
                       ("flat_stove_1", "stove_rack"), ("wine_rack_1", "stove_rack")):
        if body.startswith(head):
            return kind
    if body in ("table", "world"):
        return body
    raise ValueError(f"认不出的刚体：{body}")


def kind_of(b1, b2):
    """一对刚体 → KINDS 之一、bowl、fingers，或 None（固定安装件与环境或彼此，不算）。"""
    p, q = part(b1), part(b2)
    if p and q:
        return None if p == q == "fixed" else "fingers" if {p, q} == {"finger_l", "finger_r"} else "self"
    if not p and not q:
        raise ValueError(f"两边都不是机器人：{b1}、{b2}")
    return None if (p or q) == "fixed" else other(b2 if p else b1)


def pairs(rec):
    """接触点合并成"子步 × 刚体对"→ {sub, kind, name（机器人一侧在前）, force}，按子步排好。"""
    sub, body, force = rec["jam_contact_sub"], np.asarray(rec["jam_contact_body"], np.int64), rec["jam_contact_force"]
    names = [str(b) for b in rec["jam_bodies"]]
    flip = np.array([part(b) is None for b in names])
    body = np.where(flip[body[:, :1]], body[:, ::-1], body) if len(body) else body.reshape(0, 2)
    both = ~flip[body].any(1)
    body[both] = np.sort(body[both], axis=1)                        # 两边都是机器人：按编号排，同一对不会拆成两对
    key = np.stack([sub, body[:, 0], body[:, 1]], 1)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    f = np.bincount(inv.ravel(), weights=force, minlength=len(u)) if len(u) else np.zeros(0)
    tab = {(a, b): (kind_of(names[a], names[b]), f"{names[a]} – {names[b]}") for a, b in {(int(x), int(y)) for x, y in u[:, 1:]}}
    got = [tab[int(a), int(b)] for a, b in u[:, 1:]]
    return {"sub": u[:, 0], "kind": np.array([k or "fixed" for k, _ in got], dtype=object), "name": np.array([s for _, s in got], dtype=object), "force": f}


# ======================================================================
# 核对
# ======================================================================
def whole_diff(new, old):
    """新记录与正式批同一回合：旧记录的全部数组逐位相同（接触按刚体名对齐），meta 除 SKIP_META 外全部相同 → (比过的数组个数, 不同的项)。"""
    keys = [k for k in old if k != "meta" and not k.startswith("contact_")]
    bad = [k for k in keys if k not in new or not hs.same(new[k], old[k])]
    T = len(old["contact_mask"])
    bad += [] if len(new["contact_mask"]) == T and hs.contacts(new, T) == hs.contacts(old, T) else ["contact"]
    m0, m1 = old["meta"], new["meta"]
    bad += [f"meta.{k}" for k in sorted((m0.keys() | m1.keys()) - set(SKIP_META)) if m0.get(k, "没有") != m1.get(k, "没有")]
    return len(keys) + 1, bad


def cross_diff(rec, old):
    """新旧互核：每步第 0 个子步的关节角 = 旧的扁平状态；碗与手掌、两指的接触 = 旧的 contact_mask 逐子步 → 不同的项。"""
    T, bad = len(old["action_cmd"]), []
    if len(rec["jam_q"]) != SUB * T:
        return [f"子步数 {len(rec['jam_q'])}，应为 {SUB * T}"]
    q = np.ascontiguousarray(rec["jam_q"][::SUB])
    bad += [] if hs.same(q, np.ascontiguousarray(old["flat"][:T, 1:8])) else ["关节角"]
    names = [str(b) for b in rec["jam_bodies"]]
    new, was = {}, {}
    for s, (a, b) in zip(rec["jam_contact_sub"], rec["jam_contact_body"]):
        x, y = names[a], names[b]
        x, y = (y, x) if x.startswith("akita_black_bowl_1") else (x, y)
        if y.startswith("akita_black_bowl_1") and part(x) in ("palm", "finger_l", "finger_r"):
            new.setdefault(x, set()).add(int(s))
    for i, (b, c) in enumerate(zip(old["contact_bodies"], old["contact_class"])):
        if str(c) in ("palm", "finger_l", "finger_r"):
            t, j = np.nonzero((old["contact_mask"][:, i][:, None] >> np.arange(SUB, dtype=np.uint32)) & 1)
            if len(t):
                was[str(b)] = set((SUB * t + j).tolist())
    return bad + ([] if new == was else [f"碗与手的接触：{sorted(b for b in new.keys() | was.keys() if new.get(b) != was.get(b))}"])


def self_check(rec, geom):
    """手臂记录自己前后对不对得上 → 问题列表。角度只用来核约束行，不用来推限位。"""
    N, bad = len(rec["jam_q"]), []
    ok = lambda cond, what: None if cond else bad.append(what)
    for k in ("qd", "goal_pos", "goal_ori", "ee_pos", "ee_ori", "shoulder", "wrist", "tau_req", "tau_ctrl", "qfrc_constraint", "qfrc_actuator"):
        ok(len(rec[f"jam_{k}"]) == N and np.isfinite(rec[f"jam_{k}"]).all(), f"{k} 的长度或有 NaN")
    ok(N == SUB * rec["meta"]["steps"], "子步数")
    if bad:
        return bad
    q, qd = rec["jam_q"], rec["jam_qd"]
    ok(np.abs(q[1:] - q[:-1] - DT * qd[1:]).max() < 1e-12, "相邻子步的角度与速度（q_(i+1) = q_i + Δt·v_(i+1)）")
    ok(np.array_equal(rec["jam_qfrc_actuator"], rec["jam_tau_ctrl"]), "执行器力矩不等于同一子步的 ctrl")
    lo, hi = rec["jam_tau_range"].T
    ok(np.array_equal(np.clip(rec["jam_tau_req"], lo, hi), rec["jam_tau_ctrl"]), "裁剪后的力矩不等于请求值截到上下限")
    ok(np.allclose(rec["jam_links"], [[0, -geom["d3"], 0], [geom["a"], 0, 0], [-geom["a"], geom["d5"], 0], [0, 0, 0]], atol=1e-12), "模型里的肘部尺寸与 robot.xml 不同")
    rho = np.linalg.norm(rec["jam_wrist"] - rec["jam_shoulder"], axis=1)
    ok(np.abs(rho - reach(q[:, 3], geom)).max() < 1e-6, "肩到腕的距离与关节 4 的角度对不上")
    # 限位：约束行与同一子步的角度一一对应；反力合起来等于总约束力（没有机器人接触的子步，差只能是干摩擦）
    joints = [str(j) for j in rec["jam_joints"]]
    col = np.array([joints.index(f"robot0_joint{i}") for i in range(1, 8)])
    R = rec["jam_joint_range"][col]
    arm = np.isin(rec["jam_limit_joint"], col)
    s, j, side, f, d = (rec[f"jam_limit_{k}"][arm] for k in ("sub", "joint", "side", "force", "dist"))
    j = np.searchsorted(col, j) if len(j) else j.astype(int)
    ok((np.diff(rec["jam_limit_sub"]) >= 0).all() and (np.diff(rec["jam_contact_sub"]) >= 0).all(), "子步号没有按顺序")
    gap = np.where(side > 0, R[j, 1] - q[s, j], q[s, j] - R[j, 0])
    ok(np.abs(gap - d).max(initial=0) < 1e-12, "限位行的关节、方向或子步与角度对不上")
    want = {(int(a), int(b), 1) for a, b in zip(*np.nonzero(q > R[:, 1]))} | {(int(a), int(b), -1) for a, b in zip(*np.nonzero(q < R[:, 0]))}
    ok({(int(a), int(b), int(c)) for a, b, c in zip(s, j, side)} == want, "限位行有缺或多")
    ok((f >= 0).all(), "限位的反力是负的")
    left = rec["jam_qfrc_constraint"].copy()
    np.add.at(left, (s, j), side * f)                               # 上限的反力把关节往回推，对总约束力的贡献是 −f
    try:
        P = pairs(rec)
    except ValueError as e:
        return [*bad, str(e)]
    free = np.ones(N, bool)
    free[P["sub"][P["kind"] != "fixed"].astype(int)] = False
    ok(free.any() and np.abs(left[free]).max(initial=0) <= FRICTION + 1e-9, "可动部分没有接触的子步，总约束力减去限位反力超过干摩擦")
    return bad


# ======================================================================
# 一个回合
# ======================================================================
def angle(A, B):
    """两组旋转矩阵之间的夹角（弧度）。"""
    return np.arccos(np.clip((np.einsum("...ij,...ij->...", A, B) - 1) / 2, -1, 1))


def last_segment(p):
    """p[k] = s_(r+k) 的末端位置，k = 0 … n → k0（末段从 s_(r+k0) 开始）。"""
    near = np.linalg.norm(p - p[-1], axis=1) < NEAR
    return int(np.flatnonzero(~near)[-1]) + 1 if not near.all() else 0


def segment_ok(p, k0):
    """k0 对不对：k0 … n 都在 1 厘米以内，k0 − 1 不在。"""
    d = np.linalg.norm(p - p[-1], axis=1)
    return bool((d[k0:] < NEAR).all() and (k0 == 0 or d[k0 - 1] >= NEAR))


def window(rec, P, a, b):
    """子步 [a, b) 里：各类接触的子步数、最大法向力、和谁；关节 4 上限；被裁剪的；末帧和中位的跟踪差。P = pairs(rec)。"""
    n, inw = b - a, (P["sub"] >= a) & (P["sub"] < b)
    con = {}
    for k in ALL_KINDS:
        hit = inw & (P["kind"] == k)
        who = {str(x): [len(np.unique(P["sub"][hit & (P["name"] == x)])), float(P["force"][hit & (P["name"] == x)].max())] for x in dict.fromkeys(P["name"][hit])}
        con[k] = {"subs": len(np.unique(P["sub"][hit])), "max": float(P["force"][hit].max()) if hit.any() else None, "who": who}
    crash = inw & np.isin(P["kind"], list(KINDS))
    joints = [str(j) for j in rec["jam_joints"]]
    s = rec["jam_limit_sub"]
    lim = (s >= a) & (s < b)
    up4 = lim & (rec["jam_limit_joint"] == joints.index("robot0_joint4")) & (rec["jam_limit_side"] > 0)
    f = rec["jam_limit_force"][up4]
    rest = lim & ~up4 & np.isin(rec["jam_limit_joint"], [joints.index(f"robot0_joint{i}") for i in range(1, 8)])
    clip = rec["jam_tau_req"][a:b] != rec["jam_tau_ctrl"][a:b]
    dp = np.linalg.norm(rec["jam_goal_pos"][a:b] - rec["jam_ee_pos"][a:b], axis=1)
    da = np.degrees(angle(rec["jam_goal_ori"][a:b], rec["jam_ee_ori"][a:b]))
    return {"subs": int(n), "contact": con, "collision": int(len(np.unique(P["sub"][crash]))),
            "limit4": {"rows": int(up4.sum()), "active": int((f > 0).sum()), "median": float(np.median(f[f > 0])) if (f > 0).any() else None, "max": float(f.max()) if len(f) else None},
            "limit_other": {f"{joints[j]}{'上限' if k > 0 else '下限'}": int(np.sum(rest & (rec['jam_limit_joint'] == j) & (rec['jam_limit_side'] == k)))
                            for j, k in {(int(x), int(y)) for x, y in zip(rec["jam_limit_joint"][rest], rec["jam_limit_side"][rest])}},
            "clip": int(clip.any(1).sum()), "clip_joint": clip.sum(0).tolist(), "tau_max": np.abs(rec["jam_tau_req"][a:b]).max(0).tolist(),
            "pos": {"end": float(dp[-1]), "median": float(np.median(dp))}, "ang": {"end": float(da[-1]), "median": float(np.median(da))}}


def row_of(rec, geom, region):
    """一个回合：时序（k，移位第几步）、移位全程、末段。region = 第二条指令的起始区域。"""
    m, c = rec["meta"], rec["meta"]["start_checks"][0]
    r, n, P = m["r"], c["steps"], pairs(rec)
    a, b, k_of = SUB * r, SUB * (r + n), lambda i: None if i is None else int(i) // SUB + 1 - r
    first = lambda hit: int(hit[0]) if len(hit) else None
    p = rec["state_eef_pos"][r:r + n + 1]
    k0 = last_segment(p)
    if not segment_ok(p, k0):
        raise ValueError(f"末段的范围不对：回合 {m['episode']}")
    out = rec["jam_q"][:b + 1, 3] > geom["q_star"]                   # 第 i 个是子步 i 开始时、也就是子步 i − 1 积分之后的角度；最后一个就是 s_(r+n)
    ups = np.flatnonzero(out & ~np.r_[False, out[:-1]]) - 1         # 每一次由内侧到外侧：越过发生在哪个子步里（−1 = 起点就在外侧）
    joints = [str(j) for j in rec["jam_joints"]]
    act4 = rec["jam_limit_sub"][(rec["jam_limit_joint"] == joints.index("robot0_joint4")) & (rec["jam_limit_side"] > 0) & (rec["jam_limit_force"] > 0)]
    crash = np.isin(P["kind"], list(KINDS))

    def hit_by(lo, hi):
        i = first(P["sub"][crash & (P["sub"] >= lo) & (P["sub"] < hi)])
        return None if i is None else {"k": k_of(i), "who": sorted({f"{x}（{KINDS[kd]}）" for x, kd in zip(P["name"][crash & (P["sub"] == i)], P["kind"][crash & (P["sub"] == i)])})}
    near = np.linalg.norm(p - np.asarray(region["pos_mean"]), axis=1)
    time = {"cross": k_of(first(ups)), "cross_last": k_of(ups[-1]) if len(ups) > 1 else None, "crossings": len(ups), "outside_end": bool(out[-1]), "limit4": k_of(first(act4[act4 < b])),
            "hit_any": hit_by(0, b), "hit_move": hit_by(a, b), "hit_second": hit_by(b, SUB * m["steps"]), "lift_end": int(c["phase_steps"]["lift"]),
            "nearest": int(np.argmin(near)), "nearest_dist": float(near.min()), "k0": k0}
    return {"episode": m["episode"], "start": m["start"], "seed": m["seed"], "r": r, "n": n, "steps": m["steps"], "stuck": bool(c["dist_after"] > c["threshold"]), "success": m["success"],
            "dist_after": c["dist_after"], "ang_after_deg": c["ang_after_deg"], "states": n - k0 + 1, "time": time, "move": window(rec, P, a, b),
            "tail": window(rec, P, SUB * (r + k0), b) if k0 < n else None}


# ======================================================================
# 预测（设计第 9 节）
# ======================================================================
def predictions(rows):
    """→ [(谁、第几条, 内容, 数, True / False / None = 不可判)]。"""
    S, G = [r for r in rows if r["stuck"]], [r for r in rows if not r["stuck"]]
    have = len(S) == len(STUCK) and all(r["tail"] for r in S)
    c1, c2 = sum(r["tail"]["collision"] == 0 for r in S) if have else None, sum(r["move"]["collision"] > 0 for r in S)
    c3 = sum(r["tail"]["clip"] / r["tail"]["subs"] < 0.1 for r in S) if have else None
    a1 = sum(r["tail"]["limit4"]["active"] / r["tail"]["subs"] > 0.5 for r in S) if have else None
    a2 = sum(r["move"]["limit4"]["active"] == 0 for r in G)
    judge = lambda v, ok, full: None if v is None or not full else bool(ok(v))
    n, m = len(S) == len(STUCK), len(G) == N_EPISODES - len(STUCK)
    return [("Claude 1", "末段没有碰撞的 ≥ 16 个", f"{c1}/{len(S)}", judge(c1, lambda v: v >= 16, n)),
            ("Claude 2", "移位全程有过碰撞的 ≤ 6 个", f"{c2}/{len(S)}", judge(c2, lambda v: v <= 6, n)),
            ("Claude 3", "末段被裁剪的子步不到一成的 ≥ 14 个", f"{c3}/{len(S)}", judge(c3, lambda v: v >= 14, n)),
            ("Astra 1（只当记录器核对）", "末段超过一半的子步有关节 4 上限的约束行且反力非零的 ≥ 15 个", f"{a1}/{len(S)}", judge(a1, lambda v: v >= 15, n)),
            ("Astra 2（只当记录器核对）", "36 个到位的里，移位全程没有一次关节 4 上限反力非零的 ≥ 32 个", f"{a2}/{len(G)}", judge(a2, lambda v: v >= 32, m))]


# ======================================================================
# 报表
# ======================================================================
def num(v, fmt="{:.2f}"):
    return "—" if v is None else fmt.format(v)


def who_text(con, kinds):
    """"和谁"：各对刚体的子步数和最大法向力。"""
    out = [f"{x} {n} 子步、{f:.1f} 牛" for k in kinds for x, (n, f) in con[k]["who"].items()]
    return "；".join(out) or "—"


def hit_text(h):
    return "没有" if h is None else f"{h['k']}（{'、'.join(h['who'])}）"


def clip_text(w):
    return "—" if not w["clip"] else "、".join(f"关节 {i + 1}：{c / w['subs']:.1%}" for i, c in enumerate(w["clip_joint"]) if c)


def contact_cells(w):
    """各类接触一格：子步数 / 最大法向力（牛）。"""
    return [f"{w['contact'][k]['subs']} / {w['contact'][k]['max']:.1f}" if w["contact"][k]["subs"] else "0" for k in ALL_KINDS]


def report(rows, geom):
    S, G = [r for r in rows if r["stuck"]], [r for r in rows if not r["stuck"]]
    out = ["## 时序：17 个卡住的（移位第几步，交接那一刻是 0，之前是负数）", "",
           f"q₄* = {geom['q_star']:.4f} 弧度（a = {geom['a']}、d₃ = {geom['d3']}、d₅ = {geom['d5']} 米，取自 robot.xml）。前三项从第一步找到移位结束。末段的长度按状态数（含两端），括号里是步数。", ""]
    out += hs.table(["回合", "r / 移位步数", "① 首次越过 q₄*", "越出去的次数（最后一次）", "② 首次关节 4 上限反力", "③ 全程首次碰撞、和谁", "④ 移位内首次碰撞、和谁", "⑤ 抬升结束", "⑥ 离起始区域最近（厘米）", "⑦ 末段起点", "末段长度"],
                    [[r["episode"], f"{r['r']} / {r['n']}", num(t["cross"], "{}"), f"{t['crossings']}（{num(t['cross_last'], '{}')}）", num(t["limit4"], "{}"), hit_text(t["hit_any"]), hit_text(t["hit_move"]),
                      t["lift_end"], f"{t['nearest']}（{100 * t['nearest_dist']:.1f}）", t["k0"], f"{r['states']}（{r['n'] - t['k0']}）"] for r in S for t in [r["time"]]])
    short = [r["episode"] for r in S if r["n"] - r["time"]["k0"] < 10]
    out += [f"**末段不到 10 步的，读的时候要当心**：{'、'.join(map(str, short)) or '没有'}。", ""]
    names = [f"{v}：子步 / 最大法向力" for v in ALL_KINDS.values()]
    lim = lambda w: [f"{w['limit4']['active'] / w['subs']:.1%}", num(w["limit4"]["median"]), num(w["limit4"]["max"])]
    out += ["## 末段：17 个卡住的", ""] + hs.table(
        ["回合", "末段（移位第几步）", "子步", "碰撞的子步", *names, "关节 4 上限反力 > 0 的子步", "反力中位，牛·米", "最大", "被裁剪的子步", "是哪个关节", "末帧位置差，厘米", "末帧朝向差，度", "离起始区域，厘米", "离目标朝向，度"],
        [[r["episode"], f"{r['time']['k0'] + 1}～{r['n']}", w["subs"], w["collision"], *contact_cells(w), *lim(w), f"{w['clip'] / w['subs']:.1%}", clip_text(w), num(100 * w["pos"]["end"]), num(w["ang"]["end"]),
          num(100 * r["dist_after"], "{:.1f}"), num(r["ang_after_deg"], "{:.1f}")] for r in S for w in [r["tail"]]])
    out += ["末段里和谁接触：", ""] + [f"- {r['episode']} 号：碰撞 {who_text(r['tail']['contact'], KINDS)}；碗 {who_text(r['tail']['contact'], ['bowl'])}。" for r in S] + [""]
    out += ["## 移位全程：17 个卡住的和 36 个到位的", ""] + hs.table(
        ["组", "回合", "起点", "子步", "碰撞的子步", *names, "关节 4 上限反力 > 0 的子步", "反力中位，牛·米", "最大", "被裁剪的子步", "是哪个关节", "位置差：中位 / 末帧，厘米", "朝向差：中位 / 末帧，度", "离起始区域，厘米"],
        [["卡住" if r["stuck"] else "到位", r["episode"], r["start"], w["subs"], w["collision"], *contact_cells(w), *lim(w), f"{w['clip'] / w['subs']:.1%}", clip_text(w),
          f"{100 * w['pos']['median']:.2f} / {100 * w['pos']['end']:.2f}", f"{w['ang']['median']:.2f} / {w['ang']['end']:.2f}", num(100 * r["dist_after"], "{:.1f}")] for r in S + G for w in [r["move"]]])
    out += ["移位全程里和谁接触（只列有的）：", ""] + [f"- {'卡住' if r['stuck'] else '到位'} {r['episode']} 号：碰撞 {who_text(r['move']['contact'], KINDS)}；碗 {who_text(r['move']['contact'], ['bowl'])}。"
                                                   for r in S + G if r["move"]["collision"] or r["move"]["contact"]["bowl"]["subs"]] + [""]
    every = {k for r in rows for w in (r["move"], r["tail"]) if w for k in w["limit_other"]}
    out += [f"手臂其他限位的约束行：{'、'.join(sorted(every)) if every else '移位全程一次都没有'}。", ""]
    out += ["## 两组合计（移位全程，按回合数）", ""] + hs.table(
        ["组", "回合", "有过碰撞的", *(f"碰过{v}的" for v in ALL_KINDS.values()), "有过关节 4 上限反力的", "有过裁剪的", "到移位结束时越过 q₄* 过的", "结束时在外侧"],
        [[lab, len(g), sum(r["move"]["collision"] > 0 for r in g), *(sum(r["move"]["contact"][k]["subs"] > 0 for r in g) for k in ALL_KINDS), sum(r["move"]["limit4"]["active"] > 0 for r in g),
          sum(r["move"]["clip"] > 0 for r in g), sum(r["time"]["cross"] is not None for r in g), sum(r["time"]["outside_end"] for r in g)] for lab, g in (("卡住", S), ("到位", G))])
    out += ["## 预测", ""] + hs.table(["预测", "内容", "数", "判定"], [[w, t, v, "不可判" if ok is None else "成立" if ok else "不成立"] for w, t, v, ok in predictions(rows)])
    return out


def meta_of(path):
    with np.load(path) as z:
        return json.loads(str(z["meta"]))


if __name__ == "__main__":
    g = elbow()
    assert abs(reach(g["q_star"], g) - g["l1"] - g["l2"]) < 1e-12 and CHAINS["D"][1] == "turn on the stove"
    print(f"移位卡住的诊断自检通过：q₄* = {g['q_star']:.4f} 弧度，最远 {g['l1'] + g['l2']:.4f} 米")
