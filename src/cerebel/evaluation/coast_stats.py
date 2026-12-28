"""顺着停（L）的核对、数法、判据、预测、报表（设计见 docs/gen2/coast.md 第 5～8 节和登记）。只用 numpy，离线读逐步记录，不载入中间层。喂给模型的五样要用 torch 拼，由调用方接。

和跑批那边分开写的，都不从 coast_design 取：
registered  该跑哪些：甲、乙的规模，关着的编号，从设计原文读；种子、起点、停点从旧记录自己的 meta 读
glide       照设计从记录里的手和朝向推：从第 s 步做完起，滑几步、在哪一步锁、锁的那一刻够不够慢
stop_one / walk  甲、乙各自该停在哪几步。walk 照 J 的 walk 另写，第二次停换成先滑后锁，想挪多少在锁住那一刻量；on = False 就是原来的停法
看到的      乙的东西、标记点按 K 的办法加上看偏的向量（blur_stats.aim、dressed），交给 walk 推；做没做成、放在哪一律用真的
"""
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import align_stats as st
from cerebel.evaluation import blur_stats as bt
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pause_stats as pt
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation import retreat_stats as rt
from cerebel.evaluation.pickwait_stats import quat_turn

DOC, IDS = Path(__file__).resolve().parents[3] / "docs/gen2/coast.md", Path(__file__).with_name("coast_ids.json")
OLD = {"F": "runs/gen2_pause/bcd", "K": "runs/gen2_blur/here", "J": "runs/gen2_align/here"}
SCALE = {}                                                          # 缩小的假批次才用：{设计里的个数: 缩小以后几个}
MILLI, HALF, MOST_GLIDE, SPIN = 0.001, 0.5, 20, 1e-6                # 走不到几米、转不到几度算稳了；最多滑几步；滑的时候绕 +z 转几弧度
AWAY = 1e-7                                                         # 控制器的朝向目标和 1e-6 那个转动最多差几弧度
HOLD, EIGHT, FAST, DROP = 80, 8, 0.005, 0.08                        # 甲停几步；看继续以后第几步；在走的：一步走几米以上；掉过：变了几米以上
SEED_DRAW, DRAWS = 20270602, 10_000
EXPECT = {"moving": 735, "still": 50, "pairs": 640, "starts": 45}   # 甲一几个停点、几乎不动的几个；乙一至少几对、几个起点
LINE = {"甲一": (0.5, 1.5), "甲二": Fraction(-5, 2), "乙一": (8.5, 25.5), "乙二": Fraction(0)}
FIVE = {"等权": -5, "每条": -10}                                    # 照 K 的口径重算原位那五项
THING = {1: "akita_black_bowl_1", 2: "wine_bottle_1", 4: "akita_black_bowl_1", 5: "akita_black_bowl_1", 7: "cream_cheese_1", 9: "akita_black_bowl_1", 10: "wine_bottle_1"}      # 有东西要抓的七条
WHERE = {1: "flat_stove_1_cook_region", 2: "wooden_cabinet_1_top_side", 7: "akita_black_bowl_1", 9: "plate_1"}      # 乙四条的目的地
PUSH, PLATE = 6, "plate_1"
REACH, CARRY, REST = "去抓", "拿着走", "别的"
FRESH, PULL, FREE, NOW = "顺着", "拉回", "不停", "现在"
LEVELS, FOUR = (10, 15), (1, 2, 7, 9)
SHORT = {0: "开中层抽屉", 1: "碗放炉子", 2: "酒瓶放柜顶", 3: "开上层抽屉", 4: "碗进抽屉", 5: "碗放柜顶", 6: "推盘子", 7: "奶酪放碗里", 8: "开炉子", 9: "碗放盘子", 10: "酒瓶上架"}
MARK = ("s", "q", "r", "n", "slow")                                 # 比旧记录多记的
SKIP = ("git_commit", "batch", "seconds", "pid")


# ======================================================================
# 该跑哪些
# ======================================================================
def registered(text=None):
    """→ [{path, batch, file, block, on, instr, episode, mm, old, free, now}]。old：拉回那支的旧记录；free：甲的不停；now：乙的 J 现在。"""
    text = text or DOC.read_text()
    n = lambda pattern, s=text: int(re.search(pattern, s).group(1).replace(",", ""))
    small = lambda x: SCALE.get(x, x)
    four, table = text[text.index("## 4. 跑什么"): text.index("## 5. 怎么算")], text[text.index("4. 关着开关的"): text.index("5. 滑的规矩")]
    if n(r"F 的 ([\d,]+) 个停点") != 11 * n(r"11 条各 (\d+)") or n(r"\| ([\d,]+) \|\n\| 乙", four) != 1100 or n(r"\| ([\d,]+) \|\n\n共", four) != 3200:
        raise ValueError("设计里的局数对不上")
    out = [one("one", "甲", True, k, e) for k in range(11) for e in range(small(n(r"11 条各 (\d+)")))]
    out += [one("two", "乙", True, k, e, mm) for mm in map(int, re.search(r"七样全都偏，(\d+)、(\d+) 毫米，四条各", four).groups()) for k in FOUR for e in range(small(n(r"四条各 (\d+)", four)))]
    out += [one("off/F", "甲", False, k, e) for k in range(11) for e in range(small(n(r"F 每条前 (\d+) 个", table)))]
    a, b, c, d = map(int, re.search(r"15 毫米奶酪放碗取 (\d+)、(\d+)，别的都取 (\d+)、(\d+)", table).groups())
    ten, more = (list(map(int, x.split("、"))) for x in re.search(r"10 毫米取 ([\d、]+)，15 毫米取 ([\d、]+)，依次", table).groups())
    out += [one("off/K", "乙", False, k, e, mm) for mm, single in ((10, ten), (15, more)) for i, k in enumerate(FOUR) for e in (*((a, b) if (mm, k) == (15, 7) else (c, d)), single[i])]
    return out


def one(batch, block, on, k, e, mm=None):
    tail = f"i{k:02d}_ep{e:03d}.npz"
    file = f"steps/C_{tail}" if block == "甲" else f"steps/here_align_all{mm}_{tail}"
    return {"path": f"{batch}/{file}", "batch": batch, "file": file, "block": block, "on": on, "instr": k, "episode": e, "mm": mm, "old": f"{OLD['F' if block == '甲' else 'K']}/{file}",
            "free": f"{OLD['F']}/steps/D_{tail}" if block == "甲" else None, "now": f"{OLD['J']}/steps/here_now_{tail}" if block == "乙" else None}


def lines_of(lines, *batches):
    return [x for x in lines if x["batch"] in batches]


def by_id(lines):
    """同一个编号的放在一起读：甲按（指令、编号），乙也是，两档和关着的共用旧记录。"""
    out = {}
    for x in lines:
        out.setdefault((x["block"], x["instr"], x["episode"]), []).append(x)
    return list(out.values())


# ======================================================================
# 照设计推
# ======================================================================
def calm(P, Q, i):
    """第 i 步做完的时候，手这一步走得、转得都够慢了。第 0 步之前当作同一个状态。"""
    j = max(i - 1, 0)
    return bool(np.linalg.norm(P[i] - P[j]) < MILLI and np.degrees(np.linalg.norm(quat_turn(Q[j], Q[i]))) < HALF)


def glide(P, Q, s, T, on=True):
    """从第 s 步做完起 → (滑了几步, 锁的那一刻够不够慢)。回合在滑的半路上结束的，滑到 T。"""
    n = 0
    while on and n < MOST_GLIDE and s + n < T and not calm(P, Q, s + n):
        n += 1
    return n, calm(P, Q, s + n)


def stop_one(rec, t, on=True):
    """甲：第 t 步做完喊停，一共停 HOLD 步 → {held, stops}。"""
    T, held = len(rec["action_cmd"]), np.zeros(len(rec["action_cmd"]), int)
    n, slow = glide(rec["state_eef_pos"], rec["state_eef_quat"], t, T, on)
    d = min(HOLD, T - t)
    held[t: t + d] = np.arange(1, d + 1)
    done, locked = t + HOLD <= T, t + n < T
    return {"held": held, "stops": [{"which": None, "s": t, "q": t + n if locked else None, "r": t + HOLD if done else None, "n": n if locked else None, "slow": slow if locked else None, "held": d, "glided": n, "to": rec["state_eef_pos"][t + n] if locked else None}]}


def walk(rec, on=True):
    """乙：照 J 的 walk 另写，喊停以后先滑再锁。rec 是看到的那一份。→ {held, stops, books：[(从第几行起, 该减的手, 该减的目的地)]}。"""
    m, cmd, P, Q, q, T = rec["meta"], rec["action_cmd"], rec["state_eef_pos"], rec["state_eef_quat"], rec["state_gripper_qpos"], len(rec["action_cmd"])
    up, wide, where = st.rise(rec), q[:, 0] - q[:, 1], {w: st.spot(rec, w) for w in ("thing", "goal")}
    old = dict(zip(("thing", "goal"), map(np.array, ad.JOBS[m["instr"]].old)))
    held, stops, shift, off, left = np.zeros(T, int), [], np.zeros(2), where["goal"][0] - old["goal"], ["thing", "goal"]
    books = [(0, shift, off)]

    def halt(s, lift):
        nonlocal shift, off
        which, near = left.pop(0), False
        n, slow = glide(P, Q, s, T, on)
        a, d = s + n, n                                             # a：锁住的那一行；d：一共停了几步
        if which == "goal":
            off = where["goal"][a] - old["goal"]
        want = where[which][a if which == "goal" else 0] - old[which] - shift
        to = P[a, :2] + want
        while s + d < T and not (d - n >= ad.MOST or d >= ad.LEAST and near):
            d += 1
            near = bool(np.hypot(*(P[s + d, :2] - to)) < ad.NEAR and np.linalg.norm(P[s + d] - P[s + d - 1]) < ad.SLOW)
        held[s: s + d] = np.arange(1, d + 1)
        got = P[s + d, :2] - P[a, :2]
        shift = shift + got
        stops.append({"which": which, "s": s, "q": a, "r": s + d, "n": n, "slow": slow, "held": d, "glided": n, "lift": lift, "want": want, "to": np.r_[to, P[a, 2]], "got": got, "near": near})
        books.append((s + d, shift, off))
        return s + d
    s, n, lift, high = halt(0, None), 0, None, False
    while s < T:
        s, n = s + 1, n + 1
        if left != ["goal"]:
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
# 核对：每条问题 = (哪一条, 说明)，说明里不带数值
# ======================================================================
RULES = ("停以前逐位相同", "整局逐位相同", "随机流", "滑几步、锁在哪", "发的命令", "控制器的朝向目标", "记的账", "想挪多少", "喂的五样", "看偏", "真的历史", "非有限数", "长度", "采样", "自己前后")


def off_z(rec, i):
    """第 i 步，控制器的朝向目标和当时末端差的转动，离"绕世界 +z 转 SPIN"有多远（弧度）。比向量，不只比大小。"""
    a = SPIN
    z = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    M = rec["cap_goal_ori"][i] @ rec["cap_ee_ori"][i].T @ z.T
    return float(np.linalg.norm([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])) / 2 if np.trace(M) > 1 else np.inf


def commands(rec, stops):
    """停着的每一步该发什么，另算 → [(哪一条, 说明)]。滑的步逐个数比，锁住以后照旧的办法。"""
    P, Q, cmd, grip, bad = rec["state_eef_pos"], rec["state_eef_quat"], rec["action_cmd"], rec["gripper_action"], []
    for x in stops:
        s, n, end = x["s"], x["glided"], x["s"] + x["held"]
        free = cmd[s: s + n]
        if not (free == np.array([0, 0, 0, 0, 0, SPIN / 0.5, 0])).all():
            bad.append(("发的命令", "滑的步"))
        if any(not off_z(rec, i) <= AWAY for i in range(s, s + n)):
            bad.append(("控制器的朝向目标", "滑的步"))
        if x["q"] is not None:
            a = x["q"]
            want = np.array([np.r_[rt.cut(x["to"] - P[i], pt.SPEED) / pt.SPEED, rt.cut(quat_turn(Q[a], Q[i]), pt.TURN) / pt.TURN, 0.0] for i in range(a, end)]).reshape(-1, 7)
            if not np.abs(want - cmd[a: end]).max(initial=0) < pt.TOL:
                bad.append(("发的命令", "锁住以后"))
        g0 = rec["gripper_action_start"] if s == 0 else grip[s - 1]
        if not ((cmd[s: end, 6] == 0).all() and (grip[s: end] == g0).all()):
            bad.append(("发的命令", "爪子的命令不是 0，或者内部目标变了"))
    return bad


def alone(rec, x, chunked):
    """一个记录自己前后对得上 → [(哪一条, 说明)]；一处不过，后面的照样核。x：照设计推的停法。chunked：甲停在一口中间，剩下的动作扔掉；乙总停在一口做完的时候。"""
    m, T, bad = rec["meta"], len(rec["action_cmd"]), []
    cmd, act = rec["action_cmd"], x["held"] == 0

    def ok(cond, rule, what):
        if not cond:
            bad.append((rule, what))
    ok((rec["held"] == x["held"]).all(), "滑几步、锁在哪", "停在哪几步")
    told = [(y[i], w) for y in x["stops"] for i, w in (("s", "paused"), ("r", "unpaused")) if y[i] is not None]
    ok([(y["step"], y["kind"]) for y in m["layer"]] == told and [(y["step"], y["kind"]) for y in m["events"] if y["kind"] != "stalled"] == [*told, (T, m["finish"])], "自己前后", "报的事")
    task, own, c, count = np.cumsum(act), rec["own"], 0, []
    ok((rec["task"] == task).all() and m["task_steps"] == int(task[-1]), "自己前后", "任务步数")
    ok(((own == -1) == ~act).all() and not rec["pred"][~act].any(), "自己前后", "停着的时候读了谓词")
    for i in range(T):
        if act[i]:
            c = (0 if i and not act[i - 1] else c) + 1 if own[i] == 1 else 0
        count.append(c)
    count = np.array(count)
    ok((rec["count"] == count).all(), "自己前后", "连续成立的计数")
    hit = np.flatnonzero(own == 1)
    first = int(task[hit[0]]) if len(hit) else None
    ok(m["first"] == first and m["success"] == (first is not None), "自己前后", "首次成立")
    stop = np.flatnonzero(((count >= ad.TEN) | (task >= ad.MAX_TASK)) & act)
    ok(len(stop) and stop[0] == T - 1, "自己前后", "收尾的步")
    ok(m["finish"] == ("done" if count[-1] >= ad.TEN else "timeout") and m["ten"] == (count[-1] >= ad.TEN), "自己前后", "收尾的原因")
    ok(m["goal_true_at_start"] is False and m["unavailable"] == [] and (m["instr"] in m["achieved"]) == m["success"], "自己前后", "起点已经成立、有查不了的谓词，或者首次成立时查的和自己的对不上")
    # 采样：队列空了才采，停过以后重新采
    when, left, over = [], 0, None
    for i in range(T):
        if not act[i]:
            if i == 0 or act[i - 1]:
                over = left                                         # 停的那一刻还剩几个动作
            left = 0
            continue
        if left == 0:
            when.append(i)
            left = ad.CHUNK
        left -= 1
    want = [[i + 1, int(task[i])] for i in when]
    ok(np.flatnonzero(rec["sampled"]).tolist() == when and [[y["step"], y["task"]] for y in m["samples"]] == want, "采样", "采样的步")
    ok(m["left"] == over if chunked else all(y["queue"] == 0 for y in m["moves"]), "采样", "停的那一刻队列里还剩几个")
    noise = [y["noise"] for y in m["samples"]]
    ok(len(set(noise)) == len(noise) and (m["n_obs_steps"], m["n_action_steps"]) == (2, ad.CHUNK), "采样", "随机流没有往前走")
    ok(hs.same(cmd[act], rec["action_policy"][act].astype(np.float64)), "自己前后", "策略的动作没有原样下发")
    ok(all(y["hist"] == rs.history_digest(rec, y["step"]) for y in m["samples"]), "真的历史", "采样以前")
    return bad


def marks(rows, stops):
    """新记的 s、q、r、滑几步、够不够慢，和另推的逐项比。"""
    return [] if [{k: y.get(k) for k in MARK} for y in rows] == [{k: x[k] for k in MARK} for x in stops] else [("记的账", "s、q、r、滑几步、够不够慢")]


def ledger(rec, stops):
    """乙：每次停旧有的那几项账，和另推的比；想挪多少用 1e-12 米的容差，别的照字节。"""
    P, m, bad = rec["state_eef_pos"], rec["meta"], []
    if len(m["moves"]) != len(stops):
        bad.append(("记的账", "停了几次"))
    for a, b in zip(m["moves"], stops):
        if (a["which"], a["step"], a["lift"], a["held"], a["near"]) != (b["which"], b["s"], b["lift"], b["held"], b["near"]):
            bad.append(("记的账", "对着哪样、在第几步、一共停几步、到没到位"))
        if a["before"] != P[b["q"]].tolist() or a["after"] != P[b["r"]].tolist() or a["got"] != b["got"].tolist():
            bad.append(("记的账", "锁住的时候、继续的时候在哪，实际挪了多少"))
        if not np.abs(np.subtract(a["want"], b["want"])).max() < bt.TINY:
            bad.append(("想挪多少", "和另推的不同"))
        if not max(ad.LEAST, b["n"] + 1) <= b["held"] <= b["n"] + ad.MOST:
            bad.append(("记的账", "停的步数出界"))
    return bad


def wanted(rec, B, x):
    """乙：想挪多少，不经过 walk 再算一遍：第一次 = 起始时要抓的 + 它的偏 − 老地方；第二次 = 锁住那一刻目的地 + 它的偏 − 老地方 − 第一次实际挪了的。"""
    m, k, P, bad = rec["meta"], x["instr"], rec["state_eef_pos"], []
    (thing, goal), j = bt.ENDS[k], ad.JOBS[k]
    for i, y in enumerate(m["moves"]):
        a = y["q"]
        if i == 0:
            w = rec["state_obj_pos"][0, m["state_objects"].index(thing), :2] + B[bt.ORDER.index(thing)] - np.array(j.old[0])
        else:
            z = m["moves"][0]
            w = (rec["state_site_pos"][a, m["state_sites"].index(j.goal), :2] if j.sites else rec["state_obj_pos"][a, m["state_objects"].index(goal), :2]) + B[bt.ORDER.index(goal)] - np.array(j.old[1]) - (P[z["r"], :2] - P[z["q"], :2])
        bad += [] if np.abs(w - np.array(y["want"])).max() < bt.TINY else [("想挪多少", f"第 {i + 1} 次，从真位置另算的不同")]
    return bad


def looked(rec, saw, x, stops):
    """乙：每次量偏差，真的在哪、看到的在哪；第二次在锁住的那一刻量，喊停那一刻不量。"""
    m, j = rec["meta"], ad.JOBS[x["instr"]]
    want = [("thing", 0), ("goal", 0)] + [("goal", y["q"]) for y in stops[1:]]
    if [(y["which"], y["step"]) for y in m["looks"]] != want:
        return [("看偏", "量的次数、在第几步量")]
    at = lambda r, w, s: r["state_site_pos"][s, m["state_sites"].index(j.goal)] if w == "goal" and j.sites else r["state_obj_pos"][s, m["state_objects"].index(j.thing if w == "thing" else j.goal)]
    return [("看偏", what) for y in m["looks"] for what, r, k in (("量的时候真的在哪", rec, "real"), ("量的时候看到的在哪", saw, "seen")) if np.array(y[k], float).tobytes() != at(r, y["which"], y["step"]).tobytes()]


strip = lambda moves: [{k: v for k, v in y.items() if k not in MARK} for y in moves]


def before(rec, old, s, block):
    """停以前逐位相同：前 s 步的每一列、步号不超过 s 的采样；乙另比喂给模型的几列、第一次停的账、起始时量的。"""
    a, b, bad = rec["meta"], old["meta"], [f"前面的步 {k}" for k in pt.prefix(rec, old, s)]
    early = lambda m, key: [y for y in m[key] if y["step"] <= s]
    bad += [] if early(a, "samples") == early(b, "samples") else ["采样的摘要"]
    if block == "乙":
        n = len(early(a, "feeds"))
        bad += [] if early(a, "feeds") == early(b, "feeds") and all(hs.same(rec[k][:n], old[k][:n]) for k in st.FULL) else ["喂给模型的"]
        bad += [k for k, u, v in (("第一次停的账", strip(a["moves"][:1]), b["moves"][:1]), ("起始时量的", a["looks"][:2], b["looks"][:2]), ("七样的偏", a["bias"], b["bias"]), ("摆场景", a["placed"], b["placed"])) if u != v]
    return [("停以前逐位相同", y) for y in bad]


def whole(rec, old, block):
    """整局逐位相同：meta 只除掉提交号、批次名、用时、进程号；和 F 比再除掉 events、layer 和新加的 coast；乙 moves 里新加的几项拿掉以后比。"""
    a, b = dict(rec["meta"]), dict(old["meta"])
    bad = [k for k in sorted({*rec, *old} - {"meta"}) if k not in rec or k not in old or not hs.same(rec[k], old[k])]
    if block == "甲":
        for k in ("events", "layer", "coast"):
            bad += [f"旧记录里不该有 {k}"] if k in b else []
            a.pop(k, None)
    else:
        a["moves"] = strip(a["moves"])
    return [("整局逐位相同", y) for y in bad + [f"meta 的 {k}" for k in sorted({*a, *b} - {*SKIP}) if k not in a or k not in b or a[k] != b[k]]]


COUNTS = {"停以前": "停以前逐位相同（局）", "整局": "整局逐位相同（局）", "随机流": "随机流，同一次采样的摘要和任务步号（局）", "滑": "滑几步、锁在哪、s、q、r 照记录另推（局）", "滑的步": "滑的步：命令、控制器的朝向目标（步）", "锁的步": "锁住以后的命令另算（步）",
          "账": "乙，每次停的账、想挪多少另算（次）", "采样": "乙，喂给模型的五样（次采样）", "看偏": "乙，七样的偏、量的时候看到的（局）", "坏数": "非有限数（局）", "自己": "一局自己前后对得上（局）", "旧": "旧记录是不是该配的那一局（局）", "逐局": "另写的脚本，逐局比（局）"}


def check(rec, old, x, th):
    """一局的全部核对，喂的五样除外 → {n：核了多少, bad, saw：乙看到的那一份, x：另推的停法}。遇到不过的接着核完，只有长度不对的没法往下核。"""
    n, bad, on = Counter(), [("长度", y) for y in bt.lengths(rec)], x["on"]
    if bad:
        return {"n": n, "bad": bad, "saw": None, "x": None}
    if x["block"] == "甲":
        t, saw = old["meta"]["t"], None
        y = stop_one(rec, t, on)
        bad += marks(rec["meta"].get("coast", []), y["stops"])
        s = t
        n["滑"] += 1
    else:
        B = bt.aim(dict(x, blur="all"), th)
        saw = bt.dressed(rec, B)
        y = walk(saw, on)
        bad += marks(rec["meta"]["moves"], y["stops"]) + ledger(rec, y["stops"]) + wanted(rec, B, x) + looked(rec, saw, x, y["stops"]) + [("看偏", v) for v in bt.biased(rec, B)]
        n.update({"滑": 1, "账": len(rec["meta"]["moves"]), "看偏": 1})
        old_stops = old["meta"]["moves"]
        s = old_stops[1]["step"] if len(old_stops) > 1 else None
        if (s is None) != (len(y["stops"]) < 2) or s is not None and y["stops"][1]["s"] != s:
            bad.append(("停以前逐位相同", "第二次喊停的时刻"))
        bad += [] if all(z["hist"] == rs.history_digest(rec, z["step"]) for z in rec["meta"]["feeds"]) else [("真的历史", "喂的时候")]
    bad += commands(rec, y["stops"])
    n.update({"滑的步": sum(z["glided"] for z in y["stops"]), "锁的步": sum(z["held"] - z["glided"] for z in y["stops"])})
    same = not on or (s is None if x["block"] == "乙" else y["stops"][0]["n"] == 0)      # 该整局相同的：关着的、没有第二次停的、甲里手几乎不动的
    if s is not None:
        bad += before(rec, old, s, x["block"])
        n["停以前"] += 1
    if same:
        bad += whole(rec, old, x["block"])
        n["整局"] += 1
    a, b = bt.noise_of(rec), bt.noise_of(old)
    j = min(len(a), len(b))
    bad += [] if j and a[:j] == b[:j] else [("随机流", "两边都有的那一段")]
    n["随机流"] += 1
    bad += [("非有限数", v) for v in bt.finite(rec, y["held"])]
    n["坏数"] += 1
    bad += alone(rec, y, x["block"] == "甲")
    n["自己"] += 1
    return {"n": n, "bad": bad, "saw": saw, "x": y}


def owed(lines, stay):
    """只看清单该核几局。stay：该整局相同的有几局（几乎不动的、没有第二次停的，从旧记录另数），关着的另加。"""
    N, on = len(lines), [x for x in lines if x["on"]]
    old = {p for x in lines for p in (x["old"], x["free"] if x["on"] else None, x["now"] if x["on"] else None) if p}
    return Counter({**dict.fromkeys(("随机流", "滑", "坏数", "自己"), N), "看偏": sum(x["block"] == "乙" for x in lines), "整局": stay + N - len(on), "旧": len(old), "逐局": len(on) + len({p for x in on for p in (x["old"], x["free"], x["now"]) if p})})


def matched(rec, role, x):
    """旧记录是不是该配的那一局。role：拿它当什么用，old 拉回，free 不停，now J 的现在；是哪一支照用处定，不看文件名 → 不对的。"""
    m, k, e = rec["meta"], x["instr"], x["episode"]
    want = {"instr": k, "episode": e, "git_dirty": False, "start": e % ad.STARTS, "file": f"steps/{x[role].rsplit('/', 1)[1]}"}
    if x["block"] == "甲":
        want |= {"arm": {"old": "C", "free": "D"}[role], "seed": 98000 + 100 * k + e}
    else:
        want |= {"arm": "A", "layout": "here", "seed": 300_000 + 1000 * k + e} | ({"way": "align", "blur": "all", "mm": x["mm"]} if role == "old" else {"way": "now"})
    return [f"{y} 不对" for y, v in want.items() if m.get(y) != v]


# ======================================================================
# 一支一份
# ======================================================================
def phase(rec, t):
    """停在哪个阶段（登记 i），只看停以前的动作。"""
    k, c = rec["meta"]["instr"], rec["action_cmd"][:t, 6]
    if k not in THING:
        return REST
    z = rec["state_obj_pos"][:, rec["meta"]["state_objects"].index(THING[k]), 2]
    shut, lift = np.flatnonzero(c > 0), np.flatnonzero((c > 0) & (z[1: t + 1] - z[0] > ad.LIFT))
    return REACH if not len(shut) else CARRY if len(lift) and not (c[lift[0]:] < 0).any() else REST


def pads(rec):
    """哪几步里（任何一小步）夹爪碰着盘子，从 1 数。"""
    B, C = rec["cap_bodies"].tolist(), rec["cap_contact_body"]
    a, b = np.array([x.startswith("gripper0") for x in B]), np.array([x == f"{PLATE}_main" for x in B])
    hit = a[C[:, 0]] & b[C[:, 1]] | a[C[:, 1]] & b[C[:, 0]] if len(C) else np.zeros(0, bool)
    return set((rec["cap_contact_step"][hit] + 1).tolist())


def arm_one(rec, t, ph, stop=None):
    """甲的一支：做没做成；停点以后第 8 个任务步离停点多远（向量，米）；合爪以前手在哪、放手以前东西在哪；掉没掉；停着的时候盘子、手。stop：另推的停法，不停的那支没有。"""
    m, k, P, Q, c = rec["meta"], rec["meta"]["instr"], rec["state_eef_pos"], rec["state_eef_quat"], rec["action_cmd"][:, 6]
    T, r = len(c), t if stop is None else stop["r"]
    after = next((i for i in range(r, T) if c[i] > 0), None), next((i for i in range(r, T) if c[i] < 0), None)      # 继续以后第一次合爪、张爪以前的那一行
    thing = rec["state_obj_pos"][:, m["state_objects"].index(THING[k])] if k in THING else None
    if T < t:                                                       # 还没到停点就结束了：只有配错了编号才会这样，记成什么都没有，不报错
        return dict.fromkeys(("go", "grab", "put", "drop", "n", "slow", "far", "turn", "plate", "held touch"), None) | {"success": bool((rec["own"] == 1).any())}
    out = {"success": bool((rec["own"] == 1).any()), "go": (P[r + EIGHT] - P[t]).tolist() if r + EIGHT <= T else None, "grab": P[after[0]].tolist() if ph == REACH and after[0] is not None else None, "put": thing[after[1]].tolist() if ph == CARRY and after[1] is not None else None, "drop": None}
    if ph == CARRY:
        apart = thing - P
        out["drop"] = bool((np.linalg.norm(apart[t: (T if after[1] is None else after[1]) + 1] - apart[t], axis=1) > DROP).any())
    if stop is not None:
        plate = rec["state_obj_pos"][:, m["state_objects"].index(PLATE)]
        out |= {"n": stop["n"], "slow": stop["slow"], "far": 1000 * float(np.linalg.norm(P[t: r + 1] - P[t], axis=1).max()), "turn": max(float(np.degrees(np.linalg.norm(quat_turn(Q[t], Q[i])))) for i in range(t, r + 1)),
                "plate": 1000 * float(np.linalg.norm(plate[r] - plate[t])) if k == PUSH else None, "held touch": bool(pads(rec) & set(range(t + 1, r + 1))) if k == PUSH else None}
    return out


def row_one(k, e, new, old, free):
    """甲的一个编号。"""
    t, P, Q = old["meta"]["t"], old["state_eef_pos"], old["state_eef_quat"]
    v, ph = P[t] - P[t - 1], phase(old, t)
    arms = {FRESH: arm_one(new, t, ph, stop_one(new, t)["stops"][0]), PULL: arm_one(old, t, ph, stop_one(old, t, False)["stops"][0]), FREE: arm_one(free, t, ph)}
    flat = v[:2] / np.hypot(*v[:2]) if np.hypot(*v[:2]) > 0 else np.zeros(2)
    enough = arms[PULL]["go"] is not None and arms[FREE]["go"] is not None
    return {"instr": k, "episode": e, "start": e % ad.STARTS, "t": t, "phase": ph, "v": v.tolist(), "flat": flat.tolist(), "level": 1000 * float(np.hypot(*v[:2])), "moving": bool(np.linalg.norm(v) >= FAST and enough), "fast": bool(np.linalg.norm(v) >= FAST), "still": calm(P, Q, t), "touch": k == PUSH and t in pads(old), "arms": arms}


NO_STOP, NO_OPEN, DROPPED = "没有第二次停", "没张过爪", "掉过"


def arm_two(rec, stops):
    """乙的一支：第二次停的账、放手前一刻东西减目的地（毫米）、能不能配。stops：另推的停法，J 的现在没有停。"""
    m, k = rec["meta"], rec["meta"]["instr"]
    P, c, f = rec["state_eef_pos"], rec["action_cmd"][:, 6], st.facts(rec)
    thing = rec["state_obj_pos"][:, m["state_objects"].index(THING[k])]
    goal = rec["state_site_pos"][:, m["state_sites"].index(WHERE[k])] if WHERE[k] in m["state_sites"] else rec["state_obj_pos"][:, m["state_objects"].index(WHERE[k])]
    out = {"success": bool((rec["own"] == 1).any()), "ten": bool(m["ten"]), "kind": f["kind"], "bump": len(f["bump"]), "why": NO_STOP, "put": None}
    if stops is None or len(stops) < 2:
        return out
    x = stops[1]
    s, q, r = x["s"], x["q"], x["r"]
    j = next((i for i in range(r, len(c)) if c[i] < 0), None)
    apart, far = thing - P, lambda a, b: 1000 * float(np.linalg.norm(P[a: b + 1] - P[a], axis=1).max())
    gone = bool((np.linalg.norm(apart[s: (len(c) if j is None else j) + 1] - apart[s], axis=1) > DROP).any())
    out |= {"why": NO_OPEN if j is None else DROPPED if gone else None, "gone": gone, "put": None if j is None else (1000 * (thing[j, :2] - goal[j, :2])).tolist(), "s": s, "q": q, "r": r, "slow": x["slow"], "near": x["near"], "slid": far(s, q), "after": far(q, r), "far": far(s, r)}
    return out


def row_two(k, e, runs, old, now, th):
    """乙的一个编号：{几毫米: {顺着, 拉回}}，加上 J 的现在。runs、old：{几毫米: 记录}。"""
    arms = {}
    for mm in runs:
        B = bt.aim({"instr": k, "episode": e, "blur": "all", "mm": mm}, th)
        arms |= {f"{FRESH} {mm}": arm_two(runs[mm], walk(bt.dressed(runs[mm], B))["stops"]), f"{PULL} {mm}": arm_two(old[mm], walk(bt.dressed(old[mm], B), False)["stops"])}
    return {"instr": k, "episode": e, "start": e % ad.STARTS, "arms": arms | {NOW: arm_two(now, None)}}


ONE_NAMES = ("做没做成", "第 8 步走了多远", "合爪以前手在哪", "放手以前东西在哪", "掉没掉", "滑了几步", "够不够慢", "离喊停处最远", "转了多少", "盘子走了多少", "停着的时候碰着盘子")
TWO_NAMES = ("做没做成", "连续 10 次", "没做成的是哪样", "碰倒了几样", "能不能配", "放手以前离目的地", "喊停", "锁住", "继续", "够不够慢", "到没到位", "喊停到锁走多远", "锁到继续走多远", "离喊停处最远")
ROW_NAMES = ("停点", "阶段", "停以前最后一步", "在不在走", "是不是几乎不动", "停点那一步碰着盘子")


def steps_one(rows):
    """逐局的每一项，另写的脚本要一个一个对上。"""
    keys = ("success", "go", "grab", "put", "drop", "n", "slow", "far", "turn", "plate", "held touch")
    return {f"{w} #{r['instr']} {r['episode']}": [x.get(k) for k in keys] for r in rows for w, x in r["arms"].items()}, {f"#{r['instr']} {r['episode']}": [r["t"], r["phase"], r["v"], r["moving"], r["still"], r["touch"]] for r in rows}


def steps_two(rows):
    keys = ("success", "ten", "kind", "bump", "why", "put", "s", "q", "r", "slow", "near", "slid", "after", "far")
    return {f"{w} #{r['instr']} {r['episode']}": [x.get(k) for k in keys] for r in rows for w, x in r["arms"].items()}


# ======================================================================
# 区间
# ======================================================================
def picks():
    return np.random.default_rng(SEED_DRAW).integers(0, ad.STARTS, (DRAWS, 11, ad.STARTS))


ends = lambda v: np.quantile(v, [0.025, 0.975]).tolist() if np.isfinite(v).all() else None


def times(pick, k):
    """每次重抽里，每个起点被抽到几次 [抽了几次, 几个起点]。"""
    out = np.zeros((len(pick), ad.STARTS), np.int64)
    for j in range(ad.STARTS):
        out[:, j] = (pick[:, k] == j).sum(1)
    return out


def regained(rows, pick):
    """甲一：补回几成 = Σ v·(顺着 − 拉回) ÷ Σ v·(不停 − 拉回)，三维；按（指令、起点）整簇，先各自加总再相除 → {n, ratio, ci, bad：分母不是正数的几次}。"""
    top, low = np.zeros((11, ad.STARTS)), np.zeros((11, ad.STARTS))
    for r in rows:
        v, (a, b, c) = np.array(r["v"]), (np.array(r["arms"][w]["go"]) for w in (FRESH, PULL, FREE))
        top[r["instr"], r["start"]] += v @ (a - b)
        low[r["instr"], r["start"]] += v @ (c - b)
    ks = range(11)
    x, y = (sum(z[k][pick[:, k]].sum(1) for k in ks) for z in (top, low))
    bad = int((y <= 0).sum())
    return {"n": len(rows), "ratio": float(top.sum() / low.sum()) if low.sum() > 0 else None, "ci": None if bad else ends(x / y), "bad": bad}


def middle(items, pick):
    """一批数（每个带指令、起点）的中位和区间：同一个起点的一起抽，抽到几次算几次，每次取中位，偶数取中间两个的平均。items：[(指令, 起点, 数)]。"""
    if not items:
        return {"n": 0, "starts": 0, "mid": None, "ci": None}
    items = sorted(items, key=lambda z: z[2])
    v = np.array([z[2] for z in items], float)
    many = {k: times(pick, k) for k in {z[0] for z in items}}
    w = np.cumsum(np.stack([many[k][:, s] for k, s, _ in items], 1), 1)      # 排好序以后，累计抽到几个
    total = w[:, -1]
    at = lambda j: v[np.argmax(w >= j[:, None], 1)]                 # 从 1 数的第 j 个
    draw = np.where(total > 0, (at((total + 1) // 2) + at(total // 2 + 1)) / 2, np.nan)
    return {"n": len(v), "starts": len({(k, s) for k, s, _ in items}), "mid": float(np.median(v)), "ci": ends(draw)}


def gap(rows, cells, pick):
    """几格等权的做成之差。cells：{名字: (指令, 前者, 后者)}，每格都是全部编号 → 同 J 的 contrast，另加 low：下界的精确分数（百分点）。"""
    each, point, draw, total, size = {}, [], [], 0, set()
    for name, (k, a, b) in cells.items():
        g = [(r["start"], int(r["arms"][a]["success"]), int(r["arms"][b]["success"])) for r in rows if r["instr"] == k]
        d, s = [x - y for _, x, y in g], [z for z, _, _ in g]
        by, many = np.bincount(s, d, ad.STARTS).astype(np.int64), np.bincount(s, minlength=ad.STARTS)
        if len(set(many.tolist())) != 1:
            raise ValueError("有的起点局数不一样多")
        size.add(len(g))
        whole_ = by[pick[:, k]].sum(1)
        total = total + whole_
        draw.append(whole_ / len(g))
        point.append(Fraction(sum(d), len(d)))
        lost, up = sum(x < 0 for x in d), sum(x > 0 for x in d)
        each[name] = {"instr": k, "n": len(g), "a": sum(x for _, x, _ in g), "b": sum(y for _, _, y in g), "lost": lost, "won": up, "diff": float(point[-1]), "exact": [point[-1].numerator, point[-1].denominator], "ci": ends(draw[-1]), "p": st.mcnemar_exact(up, lost)}
    if len(size) != 1:
        raise ValueError("各格的局数不一样多")
    f, low = sum(point) / len(point), bottom(total, size.pop() * len(cells))
    return {**{x: sum(v[x] for v in each.values()) for x in ("n", "a", "b", "lost", "won")}, "diff": float(f), "exact": [f.numerator, f.denominator], "ci": ends(np.mean(draw, axis=0)), "low": [low.numerator, low.denominator], "each": each}


def bottom(total, size):
    """2.5% 那一点，百分点，精确分数：排好序线性插值，和 np.quantile 一样。total：每次重抽的整数和；size：除以几。"""
    v, at = np.sort(total), Fraction(1, 40) * (len(total) - 1)
    i = int(at)
    return 100 * (int(v[i]) + (at - i) * (int(v[min(i + 1, len(v) - 1)]) - int(v[i]))) / Fraction(size)


between = lambda x, line: x is not None and bool(x[0] > line[0] and x[1] < line[1])      # 正好碰线算没过


# ======================================================================
# 甲
# ======================================================================
def report_one(rows):
    """甲一、甲二，和只描述的。"""
    pick, ks = picks(), range(11)
    move = [r for r in rows if r["moving"]]
    back = regained(move, pick) if all(r["arms"][FRESH]["go"] for r in move) else None
    P = {f"{a} − {b}": gap(rows, {f"#{k}": (k, a, b) for k in ks}, pick) for a, b in ((FRESH, PULL), (FRESH, FREE), (PULL, FREE))}
    low = Fraction(*P[f"{FRESH} − {PULL}"]["low"])
    ok = {"甲一": back is not None and len(move) == EXPECT["moving"] and between(back["ci"], LINE["甲一"]), "甲二": low > LINE["甲二"]}
    D = {}
    for ph in (REACH, CARRY, REST):
        g = [r for r in rows if r["phase"] == ph]
        D[f"阶段 {ph}"] = {"n": len(g), **{w: sum(r["arms"][w]["success"] for r in g) for w in (FRESH, PULL, FREE)}}
    for name, g in (("全部", rows), ("在走的", move)):
        for w in (FRESH, PULL):
            x = [r["arms"][w] for r in g]
            D[f"滑 {name} {w}"] = {"n": len(x), "steps": mid([y["n"] for y in x]), "steps most": top([y["n"] for y in x]), "far": mid([y["far"] for y in x]), "far most": top([y["far"] for y in x]), "turn": mid([y["turn"] for y in x]), "turn most": top([y["turn"] for y in x]), "over 40": sum(y["far"] > 40 for y in x),
                                         "full": sum(y["n"] == MOST_GLIDE for y in x), "not slow": sum(y["n"] == MOST_GLIDE and not y["slow"] for y in x)}
    M = {}
    for name, ph, key in (("放手差", CARRY, "put"), ("合爪差", REACH, "grab")):
        for a, b in ((FRESH, PULL), (FRESH, FREE), (PULL, FREE)):
            both = [r for r in rows if r["phase"] == ph and r["level"] >= 3 and r["arms"][a][key] and r["arms"][b][key]]
            item = lambda r, a=a, b=b, key=key: (r["instr"], r["start"], 1000 * float(np.subtract(r["arms"][a][key], r["arms"][b][key])[:2] @ np.array(r["flat"])))
            M[f"{name} {a} − {b}"] = middle([item(r) for r in both], pick)
            if ph == CARRY:
                M[f"{name} {a} − {b}，碗放盘子"] = middle([item(r) for r in both if r["instr"] == 9], pick)
    push = [r for r in rows if r["instr"] == PUSH]
    D["推盘子"] = {"n": len(push), "touch": sum(r["touch"] for r in push), **{w: sum(r["arms"][w]["success"] for r in push) for w in (FRESH, PULL, FREE)}, **{f"{w} 碰着的": sum(r["arms"][w]["success"] for r in push if r["touch"]) for w in (FRESH, PULL, FREE)},
                **{f"{w} 盘子": mid([r["arms"][w]["plate"] for r in push]) for w in (FRESH, PULL)}, **{f"{w} 盘子最多": top([r["arms"][w]["plate"] for r in push]) for w in (FRESH, PULL)}, **{f"{w} 停着碰过": sum(r["arms"][w]["held touch"] for r in push) for w in (FRESH, PULL)}}
    carry = [r for r in rows if r["phase"] == CARRY]
    D["掉了"] = {"n": len(carry), **{w: sum(r["arms"][w]["drop"] for r in carry) for w in (FRESH, PULL, FREE)}}
    D["筛掉的"] = {"n": len(rows), "用上的": len(move), "走不到 5 毫米": sum(not r["fast"] for r in rows), "不够 8 步": sum(r["fast"] and not r["moving"] for r in rows)}
    return {"back": back, "pairs": P, "ok": ok, "passed": all(ok.values()), "arms": D, "mids": M}


mid, top = (lambda v: float(np.median(v)) if len(v) else None), (lambda v: float(max(v)) if len(v) else None)


# ======================================================================
# 乙
# ======================================================================
def paired(rows, k, mms, pick):
    """放手的位置，同档同编号，两边都能配的 → 差的中位（x、y、离目的地多远）、各自的中位、几对几个起点、两边各缺几局、为什么。"""
    both, lack = [], {FRESH: Counter(), PULL: Counter()}
    for r in (r for r in rows if r["instr"] == k):
        for mm in mms:
            a, b = r["arms"][f"{FRESH} {mm}"], r["arms"][f"{PULL} {mm}"]
            for w, x in ((FRESH, a), (PULL, b)):
                lack[w][x["why"]] += x["why"] is not None
            if a["why"] is None and b["why"] is None:
                both.append((r["start"], np.array(a["put"]), np.array(b["put"])))
    size = lambda f: middle([(k, s, float(f(a, b))) for s, a, b in both], pick)
    one_ = lambda i, f: mid([float(f(z[i])) for z in both])
    return {"asked": sum(r["instr"] == k for r in rows) * len(mms), "n": len(both), "starts": len({s for s, _, _ in both}), "x": size(lambda a, b: a[0] - b[0]), "y": size(lambda a, b: a[1] - b[1]), "far": size(lambda a, b: np.hypot(*a) - np.hypot(*b)), "apart": size(lambda a, b: np.hypot(*(a - b))),
            **{f"{w} {n}": one_(i, f) for i, w in ((1, FRESH), (2, PULL)) for n, f in (("x", lambda p: p[0]), ("y", lambda p: p[1]), ("far", lambda p: np.hypot(*p)))}, "lack": {w: {y: v[y] for y in (NO_STOP, NO_OPEN, DROPPED)} for w, v in lack.items()}, "lack only": {w: sum(r["arms"][f"{w} {mm}"]["why"] is not None and r["arms"][f"{o} {mm}"]["why"] is None for r in rows if r["instr"] == k for mm in mms) for w, o in ((FRESH, PULL), (PULL, FRESH))},
            "lack both": sum(r["arms"][f"{FRESH} {mm}"]["why"] is not None and r["arms"][f"{PULL} {mm}"]["why"] is not None for r in rows if r["instr"] == k for mm in mms)}


def report_two(rows):
    """乙一、乙二，和只描述的。"""
    pick = picks()
    X = {f"#{k}": paired(rows, k, LEVELS, pick) for k in FOUR} | {f"#{k} {mm} 毫米": paired(rows, k, (mm,), pick) for k in FOUR for mm in LEVELS}
    a, b = f"{FRESH} {{}}", f"{PULL} {{}}"
    P = {"两档合着 − 拉回": gap(rows, {f"{mm} 毫米 #{k}": (k, a.format(mm), b.format(mm)) for mm in LEVELS for k in FOUR}, pick)}
    for mm in LEVELS:
        P[f"{mm} 毫米 − 拉回"] = gap(rows, {f"#{k}": (k, a.format(mm), b.format(mm)) for k in FOUR}, pick)
        P[f"{mm} 毫米 − 现在"] = gap(rows, {f"#{k}": (k, a.format(mm), NOW) for k in FOUR}, pick)
    x = X["#9"]
    able = x["n"] >= EXPECT["pairs"] and x["starts"] >= EXPECT["starts"]
    ok = {"乙一": able and between(x["x"]["ci"], LINE["乙一"]), "乙二": Fraction(*P["两档合着 − 拉回"]["low"]) > LINE["乙二"]}
    five = {}
    for mm in LEVELS:                                               # 照 K 的口径：对 J 的现在，等权和每条自己的下界
        for name, ks, line in (("四条等权", FOUR, FIVE["等权"]), *((f"#{k}", (k,), FIVE["每条"]) for k in FOUR)):
            g = gap(rows, {f"#{k}": (k, a.format(mm), NOW) for k in ks}, pick)
            five[f"{mm} 毫米，{name}"] = {"low": g["low"], "line": line, "ok": Fraction(*g["low"]) > line}
    D = {}
    for mm in LEVELS:
        for k in FOUR:
            g = [r["arms"] for r in rows if r["instr"] == k]
            for w, key in ((FRESH, a.format(mm)), (PULL, b.format(mm)), (NOW, NOW)):
                y = [z[key] for z in g]
                D[f"{mm} 毫米 #{k} {w}"] = {"n": len(y), "won": sum(z["success"] for z in y), "ten": sum(z["ten"] for z in y), "bump": sum(z["bump"] > 0 for z in y), **{f"kind {c}": sum(z["kind"] == c for z in y) for c in st.KINDS}}
            both = [(z[a.format(mm)], z[b.format(mm)]) for z in g if "s" in z[a.format(mm)] and "s" in z[b.format(mm)]]
            for w, i in ((FRESH, 0), (PULL, 1)):
                y = [z[a.format(mm) if i == 0 else b.format(mm)] for z in g]
                y = [z for z in y if "s" in z]
                D[f"停 {mm} 毫米 #{k} {w}"] = {"n": len(y), "glide": mid([z["q"] - z["s"] for z in y]), "glide most": top([z["q"] - z["s"] for z in y]), "locked": mid([z["r"] - z["q"] for z in y]), "held": mid([z["r"] - z["s"] for z in y]), "slid": mid([z["slid"] for z in y]), "slid most": top([z["slid"] for z in y]), "after": mid([z["after"] for z in y]), "after most": top([z["after"] for z in y]), "far": mid([z["far"] for z in y]), "far most": top([z["far"] for z in y]),
                                                   "full": sum(z["q"] - z["s"] == MOST_GLIDE for z in y), "not slow": sum(z["q"] - z["s"] == MOST_GLIDE and not z["slow"] for z in y), "short": sum(not z["near"] for z in y)}
            D[f"停 {mm} 毫米 #{k} 多停"] = {"n": len(both), "more": mid([(u["r"] - u["s"]) - (v["r"] - v["s"]) for u, v in both])}
    return {"places": X, "able": able, "pairs": P, "ok": ok, "passed": all(ok.values()), "five": five, "arms": D}


# ======================================================================
# 预测、读法、摊平
# ======================================================================
within = lambda v, a, b: v is not None and Fraction(a) <= Fraction(v) <= Fraction(b)


def predictions(A, B):
    """按点估计、不舍入判，区间含两端；几件事连着写的都对才算成立（登记 p）。B 是 None：没有跑乙，那几条不判。"""
    say, num = lambda x: "成立" if x else "不成立", lambda v: "—" if v is None else f"{float(v):+.2f}"
    back = A["back"] and A["back"]["ratio"]
    pull, free = (100 * Fraction(*A["pairs"][f"{FRESH} − {w}"]["exact"]) for w in (PULL, FREE))
    g = A["arms"][f"滑 在走的 {FRESH}"]
    pc = "—" if back is None else f"{100 * back:.1f}%"
    slide = f"最远：中位 {g['far']:.1f}、最大 {g['far most']:.1f} 毫米；滑的步数中位 {g['steps']:g}"
    out = [["Claude 1", "甲一过，补回 70%～100%", pc, say(A["ok"]["甲一"] and within(back, "7/10", 1))], ["Claude 2", "甲二过，顺着 − 拉回在 0～+3 之间", num(pull), say(A["ok"]["甲二"] and within(pull, 0, 3))], ["Claude 3", "甲，顺着 − 不停在 −1.5～+1.0 之间", num(free), say(within(free, "-3/2", 1))],
           ["Claude 4", "甲 735 个离喊停处最远：中位 10～16 毫米，最大 25～50 毫米；滑的步数中位 4～8", slide, say(within(g["far"], 10, 16) and within(g["far most"], 25, 50) and within(g["steps"], 4, 8))]]
    more = [["Astra 1", "甲一补回 55%～90%", pc, say(within(back, "11/20", "9/10"))], ["Astra 2", "甲二顺着减拉回 −1.0～+2.5", num(pull), say(within(pull, -1, "5/2"))], ["Astra 3", "甲顺着减不停 −3.2～+0.5", num(free), say(within(free, "-16/5", "1/2"))],
            ["Astra 4", "甲 735 对，离喊停处最远的中位 10～17 毫米，最大超过 25 毫米", slide, say(within(g["far"], 10, 17) and g["far most"] > 25)]]
    if B is None:
        no = lambda who, text: [who, text, "没有跑乙", "未判"]
        return out + [no("Claude 5", "乙一过，+11～+17 毫米"), no("Claude 6", "乙二过，+0.8～+3.5"), no("Claude 7", "乙 15 毫米原位等权和 J 的“现在”比，下界仍然不高于 −5")] + more + [no("Astra 5", "乙一 +7～+17 毫米"), no("Astra 6", "乙二 +0.0～+3.0"), no("Astra 7", "乙 15 毫米原位对 J 现在，五项至少一项不过")]
    x, y = B["places"]["#9"]["x"]["mid"], 100 * Fraction(*B["pairs"]["两档合着 − 拉回"]["exact"])
    five = [v for n, v in B["five"].items() if n.startswith("15 毫米")]
    low = Fraction(*B["five"]["15 毫米，四条等权"]["low"])
    return out + [["Claude 5", "乙一过，+11～+17 毫米", num(x), say(B["ok"]["乙一"] and within(x, 11, 17))], ["Claude 6", "乙二过，+0.8～+3.5", num(y), say(B["ok"]["乙二"] and within(y, "4/5", "7/2"))], ["Claude 7", "乙 15 毫米原位等权和 J 的“现在”比，下界仍然不高于 −5", f"下界 {num(low)}", say(low <= -5)]] + more + [
        ["Astra 5", "乙一 +7～+17 毫米", num(x), say(within(x, 7, 17))], ["Astra 6", "乙二 +0.0～+3.0", num(y), say(within(y, 0, 3))], ["Astra 7", "乙 15 毫米原位对 J 现在，五项至少一项不过", f"不过的 {sum(not v['ok'] for v in five)} 项", say(any(not v["ok"] for v in five))]]


def reading(A, B):
    """第 7 节，事先说好怎么读 → [[看到什么, 下一步]]。"""
    out, g = [], A["arms"]
    if not A["ok"]["甲一"]:
        out.append(["甲一没过", "停，不跑乙。看补了多少、滑了多远，再想"])
    elif not A["ok"]["甲二"]:
        out.append(["甲一过，甲二没过", "停，不跑乙，查是哪条、哪个阶段"])
    if B is not None:
        if B["passed"]:
            out.append(["四条都过", "两处分开起草、分开批：对准里的那次停；人喊停的那一层"])
        if not B["ok"]["乙一"]:
            out.append(["甲过，乙一没过", "照报。头 8 步补回来了，不等于放手的地方跟着回来"])
        if B["ok"]["乙一"] and not B["ok"]["乙二"]:
            out.append(["乙一过，乙二没过", "x 往回了，成败上没有达标。换不换由 Jingqi 定"])
    if g[f"滑 全部 {FRESH}"]["over 40"] or g[f"滑 在走的 {FRESH}"]["far"] > 15:
        out.append(["甲全 1,100 里离喊停处最远有超过 40 毫米的，或者 735 个的中位超过 15 毫米", "人喊停的那一层先不换，喊停要停得住"])
    return out


def numbers(A, B):
    """报表里的数，摊平成 {名字: 数}：另写的脚本从原始记录重算，要全都对得上。"""
    out, two = {}, lambda c: {"lo": None, "hi": None} if c is None else {"lo": c[0], "hi": c[1]}

    def put(head, v):
        for k, x in v.items():
            if k == "ci":
                out.update({f"{head} {a}": b for a, b in two(x).items()})
            elif isinstance(x, dict):
                put(f"{head} {k}", x)
            elif k not in ("exact", "instr"):
                out[f"{head} {k}"] = x
    for name, R in (("甲", A), ("乙", B)):
        if R is not None:
            put(name, {k: v for k, v in R.items()})
    return out | {f"预测 {w}": v for w, _, _, v in predictions(A, B)}


# ======================================================================
# 报表
# ======================================================================
name = lambda k: f"#{k} {SHORT[k]}"
pct, span, tenth = (lambda v: f"{100 * v:+.1f}"), (lambda c: "—" if c is None else f"{100 * c[0]:+.1f}～{100 * c[1]:+.1f}"), (lambda v: "—" if v is None else f"{v:.1f}")
signed, wide = (lambda v: "—" if v is None else f"{v:+.1f}"), (lambda c: "—" if c is None else f"{c[0]:+.1f}～{c[1]:+.1f}")
tick = lambda b: "过" if b else "**没过**"


def lines_one(A):
    P, D, M, back, out = A["pairs"], A["arms"], A["mids"], A["back"], []
    out += ["## 甲：补回几成", "", f"735 个停点合着算，补回 **{100 * back['ratio']:.1f}%**（{100 * back['ci'][0]:.1f}%～{100 * back['ci'][1]:.1f}%），重抽里分母不是正数的 {back['bad']} 次。" if back and back["ci"] else "算不了。", "",
            f"没进这 735 个的：停以前最后一步走不到 5 毫米的 {D['筛掉的']['走不到 5 毫米']} 个，走得够、后面不够 8 个任务步的 {D['筛掉的']['不够 8 步']} 个，加起来是全部 {D['筛掉的']['n']:,} 个。", ""]
    out += ["## 甲：做成，三支并列", "", *hs.table(["", "几局", FRESH, PULL, FREE, "顺着 − 拉回", "95% 区间", "丢几个", "救回几个", "顺着 − 不停", "95% 区间"], [[n, v["n"], v["a"], v["b"], P[f"{FRESH} − {FREE}"]["each"][q]["b"] if q else P[f"{FRESH} − {FREE}"]["b"], pct(v["diff"]), span(v["ci"]), v["lost"], v["won"], pct(z["diff"]), span(z["ci"])]
            for n, q, v, z in [("**11 条等权**", None, P[f"{FRESH} − {PULL}"], P[f"{FRESH} − {FREE}"])] + [(name(k), f"#{k}", P[f"{FRESH} − {PULL}"]["each"][f"#{k}"], P[f"{FRESH} − {FREE}"]["each"][f"#{k}"]) for k in range(11)]]), f"拉回 − 不停：{pct(P[f'{PULL} − {FREE}']['diff'])}（{span(P[f'{PULL} − {FREE}']['ci'])}）。", ""]
    out += ["## 甲：停在哪个阶段", "", *hs.table(["", "几局", FRESH, PULL, FREE], [[ph, *(D[f"阶段 {ph}"][c] for c in ("n", FRESH, PULL, FREE))] for ph in (REACH, CARRY, REST)])]
    out += ["## 甲：滑几步、滑多远、转多少", "", "离喊停处最远：从喊停到继续，手离喊停处的三维距离，取最大。", "", *hs.table(["", "", "几局", "滑几步：中位 / 最多", "离喊停处最远（毫米）：中位 / 最大", "转多少（度）：中位 / 最大", "超过 40 毫米的", "滑满 20 步的", "其中还没稳的"], [[n if w == FRESH else "", w, x["n"], f"{x['steps']:g} / {x['steps most']:g}", f"{tenth(x['far'])} / {tenth(x['far most'])}", f"{tenth(x['turn'])} / {tenth(x['turn most'])}", x["over 40"], x["full"], x["not slow"]] for n in ("全部", "在走的") for w in (FRESH, PULL) for x in [D[f"滑 {n} {w}"]]])]
    out += ["## 甲：放手差、合爪差", "", "沿停的那一刻手水平走的方向，负的是短了；只算那一步水平走了 3 毫米以上、两支都有那件事的（毫米，差的中位）。", "", *hs.table(["", "几对", "差", "95% 区间"], [[n, x["n"], signed(x["mid"]), wide(x["ci"])] for n, x in M.items()])]
    p = D["推盘子"]
    out += ["## 甲：推盘子单列", "", *hs.table(["", FRESH, PULL, FREE], [[f"做成，共 {p['n']}", *(p[w] for w in (FRESH, PULL, FREE))], [f"停点那一步夹爪碰着盘子的 {p['touch']} 局里做成", *(p[f"{w} 碰着的"] for w in (FRESH, PULL, FREE))], ["停着的时候盘子走了多少（毫米）：中位 / 最多", *(f"{tenth(p[f'{w} 盘子'])} / {tenth(p[f'{w} 盘子最多'])}" for w in (FRESH, PULL)), "—"], ["停着的时候碰着过盘子的几局", *(p[f"{w} 停着碰过"] for w in (FRESH, PULL)), "—"]]),
            "## 甲：掉了东西的", "", f"拿着走的时候停的 {D['掉了']['n']} 局里：" + "，".join(f"{w} {D['掉了'][w]}" for w in (FRESH, PULL, FREE)) + "。", ""]
    return out


def lines_two(B):
    X, P, D, out = B["places"], B["pairs"], B["arms"], []
    x = X["#9"]
    put = lambda q, v: [q, f"{v['n']} / {v['starts']}", f"{signed(v['x']['mid'])}（{wide(v['x']['ci'])}）", f"{signed(v['y']['mid'])}（{wide(v['y']['ci'])}）", f"{signed(v['far']['mid'])}（{wide(v['far']['ci'])}）", tenth(v["apart"]["mid"]), " → ".join(f"{signed(v[f'{w} x'])}，{signed(v[f'{w} y'])}，{tenth(v[f'{w} far'])}" for w in (PULL, FRESH))]
    head = ["", "几对 / 几个起点", "x 的差", "y 的差", "离目的地的差", "两边放手处相隔", "拉回 → 顺着：x，y，离目的地"]
    out += ["## 乙：碗放盘子，放手前一刻碗减盘", "", "同档同编号，顺着 − 拉回，差的中位（毫米）。能不能配，两边的表现都有份，所以只说可比的这些局。" + ("" if B["able"] else "**配上的不够，不可判。**"), "", *hs.table(head, [put("**两档合着**", x)] + [put(f"{mm} 毫米", X[f"#9 {mm} 毫米"]) for mm in LEVELS])]
    out += ["没配上的，两边各缺几局、为什么。配上的 + 两边都缺的 + 只有一边缺的 = 一共：", "", *hs.table(["", "一共", "配上", "两边都缺", "", NO_STOP, NO_OPEN, DROPPED, "只有这边缺的"], [[f"{name(k)}" if w == FRESH else "", X[f"#{k}"]["asked"] if w == FRESH else "", X[f"#{k}"]["n"] if w == FRESH else "", X[f"#{k}"]["lack both"] if w == FRESH else "", w, *(X[f"#{k}"]["lack"][w][y] for y in (NO_STOP, NO_OPEN, DROPPED)), X[f"#{k}"]["lack only"][w]] for k in FOUR for w in (FRESH, PULL)])]
    out += ["## 乙：另三条的放手位置", "", *hs.table(head, [put(f"{name(k)}{'，两档合着' if not s else s}", X[f"#{k}{s}"]) for k in (1, 2, 7) for s in ("", *(f" {mm} 毫米" for mm in LEVELS))])]
    three = lambda mm, k, c: " / ".join(str(D[f"{mm} 毫米 #{k} {w}"][c]) for w in (FRESH, PULL, NOW))
    out += ["## 乙：做成", "", *hs.table(["", "几局", "顺着 / 拉回 / 现在", "顺着 − 拉回", "95% 区间", "丢几个", "救回几个", "顺着 − 现在", "95% 区间", "丢几个", "救回几个"], [["**两档合着，等权**", P["两档合着 − 拉回"]["n"], f"{P['两档合着 − 拉回']['a']} / {P['两档合着 − 拉回']['b']}", pct(P["两档合着 − 拉回"]["diff"]), span(P["两档合着 − 拉回"]["ci"]), P["两档合着 − 拉回"]["lost"], P["两档合着 − 拉回"]["won"], "", "", "", ""]]
            + [[n, u["n"], c, pct(u["diff"]), span(u["ci"]), u["lost"], u["won"], pct(v["diff"]), span(v["ci"]), v["lost"], v["won"]] for mm in LEVELS for n, u, v, c in [(f"**{mm} 毫米，四条等权**", P[f"{mm} 毫米 − 拉回"], P[f"{mm} 毫米 − 现在"], f"{P[f'{mm} 毫米 − 拉回']['a']} / {P[f'{mm} 毫米 − 拉回']['b']} / {P[f'{mm} 毫米 − 现在']['b']}")] + [(f"{mm} 毫米，{name(k)}", P[f"{mm} 毫米 − 拉回"]["each"][f"#{k}"], P[f"{mm} 毫米 − 现在"]["each"][f"#{k}"], three(mm, k, "won")) for k in FOUR]])]
    out += ["## 乙：照 K 的口径重算原位那五项（对 J 的现在）", "", *hs.table(["", "下界（百分点）", "要高于", ""], [[n, f"{float(Fraction(*v['low'])):+.2f}", v["line"], tick(v["ok"])] for n, v in B["five"].items()])]
    out += ["## 乙：连续 10 次成立的口径；没做成的；碰倒的", "", "顺着 / 拉回 / 现在。", "", *hs.table(["", "几局", "连续 10 次成立", *st.KINDS, "碰到别的东西"], [[f"{mm} 毫米，{name(k)}", D[f"{mm} 毫米 #{k} {FRESH}"]["n"], three(mm, k, "ten"), *(three(mm, k, f"kind {c}") for c in st.KINDS), three(mm, k, "bump")] for mm in LEVELS for k in FOUR])]
    pair_ = lambda q, a, b: f"{tenth(q[a])} / {tenth(q[b])}"
    out += ["## 乙：第二次停", "", "走多远都是毫米，中位 / 最大：喊停到锁是离喊停处最远，锁到继续是离锁住处最远，全程是离喊停处最远。", "", *hs.table(["", "", "几局", "滑几步：中位 / 最多", "锁住以后几步", "一共停几步", "喊停到锁", "锁到继续", "全程", "滑满 20 步的，还没稳的", "没挪到位的", "比拉回多停几步"], [[f"{mm} 毫米，{name(k)}" if w == FRESH else "", w, q["n"], f"{q['glide']:g} / {q['glide most']:g}" if q["n"] else "—", f"{q['locked']:g}" if q["n"] else "—", f"{q['held']:g}" if q["n"] else "—", pair_(q, "slid", "slid most"), pair_(q, "after", "after most"), pair_(q, "far", "far most"), f"{q['full']}，{q['not slow']}", q["short"], signed(D[f"停 {mm} 毫米 #{k} 多停"]["more"]) if w == FRESH else ""] for mm in LEVELS for k in FOUR for w in (FRESH, PULL) for q in [D[f"停 {mm} 毫米 #{k} {w}"]]])]
    return out


def lines(A, B):
    """A：甲的报表；B：乙的，没有跑就是 None。"""
    ok = A["ok"] | (B["ok"] if B else {})
    v, back = A["pairs"][f"{FRESH} − {PULL}"], A["back"]
    got = {"甲一": "算不了" if not back or back["ci"] is None else f"{100 * back['ratio']:.1f}%（{100 * back['ci'][0]:.1f}%～{100 * back['ci'][1]:.1f}%）", "甲二": f"{pct(v['diff'])}（{span(v['ci'])}），下界 {float(Fraction(*v['low'])):+.2f}"}
    if B:
        x, y = B["places"]["#9"], B["pairs"]["两档合着 − 拉回"]
        got |= {"乙一": ("" if B["able"] else "不可判：配上的不够。") + f"{signed(x['x']['mid'])} 毫米（{wide(x['x']['ci'])}），{x['n']} 对、{x['starts']} 个起点", "乙二": f"{pct(y['diff'])}（{span(y['ci'])}），下界 {float(Fraction(*y['low'])):+.2f}"}
    text = {"甲一": ("补回来没有：少走的那一截补回几成", "区间整个在 50%～150% 之间"), "甲二": ("等权不劣：做成，顺着 − 拉回，11 条等权", "下界高于 −2.5 个百分点"), "乙一": ("x 有没有往回：碗放盘子，两档合着", "区间整个在 +8.5～+25.5 毫米之间"), "乙二": ("有没有用：做成，顺着 − 拉回，四条 × 两档等权", "下界高于 0")}
    out = ["## 四条判据", "", "过没过拿没有取整的数判，正好碰线算没过。没过只说明没达标。", "", *hs.table(["", "量什么", "数", "过线", ""], [[f"**{q}**", text[q][0], got.get(q, "没有跑"), text[q][1], tick(ok[q]) if q in ok else "未判"] for q in text])]
    out += lines_one(A) + (lines_two(B) if B else ["## 乙", "", "甲没过，乙没有跑。" if not A["passed"] else "还没有跑。", ""])
    return out + ["## 预测", "", *hs.table(["", "内容", "数", "判定"], predictions(A, B)), "## 照第 7 节怎么读", "", *hs.table(["看到什么", "下一步"], reading(A, B) or [["甲两条都过", "接着跑乙"]])]


def ids():
    return json.loads(IDS.read_text())


if __name__ == "__main__":
    from cerebel.evaluation import coast_synth
    coast_synth.main()
