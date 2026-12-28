"""看偏（K）的核对、数法、判据、预测、报表（设计见 docs/gen2/blur.md 第 5～8 节和登记）。只用 numpy，离线读逐步记录，不载入中间层。喂给模型的五样要用 torch 拼，借 J 的 align_replay，由调用方接。

和跑批那边分开写的，都不从 blur_design 取：
registered  该跑哪些：从设计原文第 4 节的表、第 6 节第 1 条的编号里读出来，每个文件名、起点、对应 J 的哪两局都由它推
aim         一局里七样各偏多少：照登记的公式重新生成整张角度表，再按东西、标记点的名字挑该偏的；不看记录里写的
看到的     dressed：真状态加上 aim 的向量，另造一份记录。J 的 walk、due 都照设计从头推，把这一份交给它们，推出来的就是看偏以后该停在哪、该挪多少、该喂什么；做没做成那些一律用真的那一份
数法、碰倒、掉了都是 J 的 facts；J 的记录和 K 的走同一个函数
"""
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import align_stats as st
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pause_stats as pt
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation import retreat_stats as rt
from cerebel.evaluation.pause_design import SHORT
from cerebel.evaluation.pickwait_stats import quat_turn

DOC = Path(__file__).resolve().parents[3] / "docs/gen2/blur.md"
LAYOUTS, BLURS = {"原位": "here", "挪了要抓的": "thing", "挪了目的地": "goal"}, {"全都偏": "all", "只偏要抓的": "thing", "只偏目的地": "goal"}
SAY = {v: k for k, v in LAYOUTS.items()}
SAY_BLUR = {v: k for k, v in BLURS.items()}
SCALE = {}                                                          # 缩小的假批次才用：{设计里的个数: 缩小以后几个}
ORDER = ("akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1", "wooden_cabinet_1", "flat_stove_1", "wine_rack_1")      # 角度表第三维
ENDS = {1: ("akita_black_bowl_1", "flat_stove_1"), 2: ("wine_bottle_1", "wooden_cabinet_1"), 7: ("cream_cheese_1", "akita_black_bowl_1"), 9: ("akita_black_bowl_1", "plate_1")}      # 每条指令：要抓的，目的地（设施写设施的名字）
SEVEN_OF = {"wooden_cabinet_1": 4, "flat_stove_1": 2, "wine_rack_1": 1}
TINY = 1e-12                                                        # 只给两次停的想挪多少用
SEED_ANGLE, SEED_DRAW, DRAWS, LEVELS = 20270501, 20270502, 10_000, (10, 15, 20)
LINES = {"原位等权": -5, "原位每条": -10, "挪了要抓的等权": 0, "挪了目的地等权": 0}
SHY, BOLD, FIFTY = 0.9, 1.1, 50                                     # 手偏的比例小于、大于多少另写一句；挪了的三档共同的前几个
EXTRA = ("blur", "mm", "bias", "looks")                             # 比 J 的记录多出来的几项
SKIP = ("git_commit", "batch", "seconds", "pid")
NOW, ALIGN = "now", "align"


# ======================================================================
# 该跑哪些，从设计原文读
# ======================================================================
def registered(text=None):
    """→ [{batch, cell, layout, blur, mm, instr, episode, start, seed, file, align：J 的对准那一局, now：J 的现在那一局}]。"""
    text = text or DOC.read_text()
    part = text[text.index("## 4. 跑什么"): text.index("## 5. 怎么算")]
    out, n = [], lambda s: int(re.search(r"\d+", s).group())
    for line in part.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if c[0] not in LAYOUTS:
            continue
        for mm, many in zip(LEVELS, c[3:6]):
            for k in map(int, re.findall(r"#(\d+)", c[2])) if many else ():
                out += [one(LAYOUTS[c[0]], BLURS[c[1]], mm, k, e) for e in range(SCALE.get(n(many), n(many)))]
    six = text[text.index("## 6. 核对"):]
    a, b = re.search(r"原位四条各取 ([\d、 ]+)；挪了要抓的三条、挪了目的地两条，各取 ([\d、 ]+)。", six).groups()
    ids = lambda s: [int(x) for x in re.findall(r"\d+", s)]
    out += [one(w, "all", 0, k, e) for w, ks, v in (("here", (1, 2, 7, 9), a), ("thing", (1, 2, 7), b), ("goal", (7, 9), b)) for k in ks for e in ids(v)]
    return out


def one(layout, blur, mm, k, e):
    folder, tail = "here" if layout == "here" else "moved", f"i{k:02d}_ep{e:03d}.npz"
    mine = f"steps/{layout}_align_{tail}" if mm == 0 else f"steps/{layout}_align_{blur}{mm}_{tail}"
    return {"batch": "zero" if mm == 0 else folder, "cell": f"{layout}_{blur}{mm}", "layout": layout, "blur": blur, "mm": mm, "instr": k, "episode": e, "start": e % ad.STARTS, "seed": 300_000 + 1000 * k + e, "file": mine,
            "align": f"{folder}/steps/{layout}_align_{tail}", "now": f"{folder}/steps/{layout}_now_{tail}"}


def by_id(lines):
    out = {}
    for x in lines:
        out.setdefault((x["instr"], x["episode"]), []).append(x)
    return out


def table():
    return 2 * np.pi * np.random.default_rng(SEED_ANGLE).random((11, 400, 7))


def aim(x, th):
    """登记的这一局 → 七样各偏多少 [7, 2]（米），按名字挑该偏的。"""
    thing, goal = ENDS[x["instr"]]
    on = {"all": ORDER, "thing": (thing,), "goal": (goal,)}[x["blur"]]
    a = th[x["instr"], x["episode"]]
    full = x["mm"] / 1000 * np.stack([np.cos(a), np.sin(a)], 1)
    return np.where(np.array([o in on for o in ORDER])[:, None], full, 0.0)


def dressed(rec, B):
    """真的记录 → 看到的那一份：东西、标记点按名字加上各自的向量；真的历史的摘要另外核过，这里换成看到的，J 的核法才能接着用。"""
    m = rec["meta"]
    things, sites = [ORDER.index(o) for o in m["state_objects"]], [next(i for i, f in enumerate(ORDER) if s.startswith(f)) for s in m["state_sites"]]
    if Counter(ORDER[i] for i in sites) != SEVEN_OF:
        raise ValueError("标记点归不到设施上")
    P, S = rec["state_obj_pos"].copy(), rec["state_site_pos"].copy()
    P[..., :2] += B[things]
    S[..., :2] += B[sites]
    out = dict(rec, state_obj_pos=P, state_site_pos=S)
    mark = lambda ys: [dict(y, hist=rs.history_digest(out, y["step"])) for y in ys]
    out["meta"] = dict(m, samples=mark(m["samples"]), feeds=mark(m["feeds"]))
    return out


# ======================================================================
# 核对：每条问题 = (哪一条, 说明)，说明里不带数值
# ======================================================================
RULES = ("对照", "偏 0 和 J 逐位相同", "起始状态", "随机流", "七样各偏多少", "量的时候看到的", "两次停想挪多少", "喂的五样", "真的历史", "非有限数", "长度", "停在哪几步", "挪手的账", "采样", "摆场景", "自己前后")


def finite(rec, held):
    """只有照设计推出来的停步，action_policy 整行是 NaN；别的数都要有限。"""
    bad = [k for k, v in rec.items() if isinstance(v, np.ndarray) and v.dtype.kind == "f" and k != "action_policy" and not np.isfinite(v).all()]
    a, stop = rec["action_policy"], held > 0
    if len(a) != len(stop):
        return [*bad, "action_policy 的长度"]
    return bad + ([] if np.isnan(a[stop]).all() else ["停步的占位不是整行 NaN"]) + ([] if np.isfinite(a[~stop]).all() else ["执行的步有坏数"])


def biased(rec, B):
    """记下的七样各偏多少，和重新生成的逐字节相同。大小、方向、哪些偏、同一件设施一起偏，都在里面。"""
    b = np.array(rec["meta"].get("bias", []), float)
    return [] if b.shape == (7, 2) and b.tobytes() == np.asarray(B, float).tobytes() else ["和重新生成的不同"]


def looked(rec, saw, x):
    """每次量偏差：起始时两端各一次，第二次停再量目的地；真的那份是那一步的真状态，看到的那份是它加上重新生成的向量，都逐字节比。"""
    m, j, bad = rec["meta"], ad.JOBS[x["instr"]], []
    want = [("thing", 0), ("goal", 0)] + [("goal", y["step"]) for y in m["moves"][1:]]
    looks = m.get("looks", [])
    if [(y["which"], y["step"]) for y in looks] != want:
        return ["量的次数、对着哪样、在第几步"]
    at = lambda r, w, s: r["state_site_pos"][s, m["state_sites"].index(j.goal)] if w == "goal" and j.sites else r["state_obj_pos"][s, m["state_objects"].index(j.thing if w == "thing" else j.goal)]
    same = lambda a, b: np.array(a, float).tobytes() == b.tobytes()
    for y in looks:
        bad += [] if same(y["real"], at(rec, y["which"], y["step"])) else ["真的在哪"]
        bad += [] if same(y["seen"], at(saw, y["which"], y["step"])) else ["看到的在哪"]
    return bad


def stopped(rec, partner, B, x):
    """第一次停：想挪的 − J 同编号同布局对准想挪的 = 要抓的偏的向量。第二次停：停以前目的地的真位置 + 它的偏 − 老地方 − 已经实际挪了的 = 记下来想挪的。→ (核了几次, 问题)"""
    m, k = rec["meta"], x["instr"]
    (thing, goal), j = ENDS[k], ad.JOBS[k]
    moves, bad = m["moves"], []
    if not moves or not partner["meta"]["moves"]:
        return 0, ["没有停过"]
    gap = np.subtract(moves[0]["want"], partner["meta"]["moves"][0]["want"]) - B[ORDER.index(thing)]
    bad += [] if np.abs(gap).max() < TINY else ["第一次"]
    for y in moves[1:]:
        s = y["step"]
        real = rec["state_site_pos"][s, m["state_sites"].index(j.goal), :2] if j.sites else rec["state_obj_pos"][s, m["state_objects"].index(goal), :2]
        first = moves[0]
        done = rec["state_eef_pos"][first["step"] + first["held"], :2] - rec["state_eef_pos"][first["step"], :2]
        want = real + B[ORDER.index(goal)] - np.array(j.old[1]) - done
        bad += [] if np.abs(want - y["want"]).max() < TINY else ["第二次"]
    return len(moves), bad


def lengths(rec):
    """每一列的长度、步数。不对就没法往下核。"""
    m, T = rec["meta"], len(rec["action_cmd"])
    bad = [k for k in (*hs.STEP_KEYS, *pt.EXTRA, "contact_mask", *rt.ARM_KEYS) if k not in rec or len(rec[k]) != T] + [k for k in hs.STATE_KEYS if k not in rec or len(rec[k]) != T + 1]
    return bad + ([] if m["steps"] == T == m["n_steps"] and not m["missing"] else ["步数，或有没录到的"])


def alone(rec, saw, n):
    """一个记录自己前后对得上 → [(哪一条, 说明)]。照 J 的 one_check 核的那些，另写一份：一处不过，后面的照样核完；该停在哪、想挪多少从看到的那一份照设计推，手和谓词照真的。"""
    m, T, bad, x = rec["meta"], len(rec["action_cmd"]), [], st.walk(saw)
    P, Q, cmd, act = rec["state_eef_pos"], rec["state_eef_quat"], rec["action_cmd"], x["held"] == 0

    def ok(cond, rule, what):
        if not cond:
            bad.append((rule, what))
    ok((rec["held"] == x["held"]).all(), "停在哪几步", "和照设计推的不同")
    ok(len(x["stops"]) == len(m["moves"]), "停在哪几步", "停了几次")
    for a, b in zip(m["moves"], x["stops"]):
        s, d = b["step"], b["held"]
        ok((a["which"], a["step"], a["lift"], a["held"], a["near"]) == (b["which"], s, b["lift"], d, b["near"]), "挪手的账", "对着哪样、在第几步、停几步、到没到位")
        ok(a["queue"] == 0, "挪手的账", "停的那一刻队列不是空的")
        ok(a["before"] == P[s].tolist() and a["after"] == P[s + d].tolist() and a["got"] == b["got"].tolist() and np.abs(np.subtract(a["want"], b["want"])).max() < TINY, "挪手的账", "停前、停后在哪，想挪、实际挪了多少")
        want = [np.r_[rt.cut(b["to"] - P[i], pt.SPEED) / pt.SPEED, rt.cut(quat_turn(Q[s], Q[i]), pt.TURN) / pt.TURN, 0.0] for i in range(s, s + d)]
        ok(np.abs(np.array(want) - cmd[s:s + d]).max() < pt.TOL, "挪手的账", "停住的命令和另算的不同")
        g0 = rec["gripper_action_start"] if s == 0 else rec["gripper_action"][s - 1]
        ok((cmd[s:s + d, 6] == 0).all() and (rec["gripper_action"][s:s + d] == g0).all(), "挪手的账", "爪子的命令不是 0，或者内部目标变了")
        n["挪手"] += 1
    told = [(b["step"] + d, w) for b in x["stops"] for d, w in ((0, "paused"), (b["held"], "unpaused"))]
    ok([(y["step"], y["kind"]) for y in m["layer"]] == told and [(y["step"], y["kind"]) for y in m["events"] if y["kind"] != "stalled"] == [*told, (T, m["finish"])], "自己前后", "报的事")
    # 任务步、谓词、计数、首次成立、收尾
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
    # 采样：每 8 个任务步一次，停着的时候一次都没有
    when = np.flatnonzero(act & ((task - 1) % ad.CHUNK == 0))
    want = [[int(i) + 1, int(task[i])] for i in when]
    ok(np.flatnonzero(rec["sampled"]).tolist() == when.tolist() and [[y["step"], y["task"]] for y in m["samples"]] == want, "采样", "采样的步")
    ok([y["step"] for y in m["feeds"]] == [s for s, _ in want] and all(len(rec[k]) == len(want) for k in st.FULL), "采样", "策略被叫的步和采样的步对不上")
    noise = [y["noise"] for y in m["samples"]]
    ok(len(set(noise)) == len(noise) and (m["n_obs_steps"], m["n_action_steps"]) == (2, ad.CHUNK), "采样", "随机流没有往前走")
    ok(hs.same(cmd[act], rec["action_policy"][act].astype(np.float64)), "自己前后", "策略的动作没有原样下发")
    n["局"] += 1
    return bad


def noise_of(rec):
    return [(y["noise"], y["task"]) for y in rec["meta"]["samples"]]


def zero_same(rec, partner):
    """偏 0：和 J 的整条记录逐位相同，只除掉新加的几项、提交号、批次名、用时、进程号 → 不同的是哪几项。"""
    a, b = rec["meta"], partner["meta"]
    bad = [k for k in sorted({*rec, *partner} - {"meta"}) if k not in rec or k not in partner or not hs.same(rec[k], partner[k])]
    return bad + [f"meta 的 {k}" for k in sorted({*a, *b} - {*SKIP, *EXTRA}) if k not in a or k not in b or a[k] != b[k]] + [f"meta 的 {k} 没有" for k in EXTRA if k not in a]


def check(rec, partner, x, th, angles):
    """一局的全部核对，喂的五样除外；遇到不过的接着核完，只有长度不对的没法往下核 → {n：核了多少, bad：[(哪一条, 说明)], saw：看到的那一份}。partner：J 同编号同布局的对准。"""
    n, bad, B = Counter(), [], aim(x, th)
    say = lambda rule, d: bad.extend((rule, y) for y in d)
    say("长度", lengths(rec))
    if bad:
        return {"n": n, "bad": bad, "saw": None}
    saw = dressed(rec, B)
    if x["mm"] == 0:
        say("偏 0 和 J 逐位相同", zero_same(rec, partner))
        n["偏 0 逐位"] += 1
    say("起始状态", st.same_start(rec, partner))
    n["起始"] += 1
    a, b = noise_of(rec), noise_of(partner)
    j = min(len(a), len(b))
    say("随机流", [] if j and a[:j] == b[:j] and (x["mm"] or len(a) == len(b)) else ["两边都有的那一段不同"])
    n.update({"随机流": 1, "随机流 次": j})
    say("七样各偏多少", biased(rec, B))
    n["七样"] += 1
    say("量的时候看到的", looked(rec, saw, x))
    n["量"] += len(rec["meta"].get("looks", []))
    many, d = stopped(rec, partner, B, x)
    say("两次停想挪多少", d)
    n["想挪"] += many
    say("真的历史", [] if all(y["hist"] == rs.history_digest(rec, y["step"]) for y in (*rec["meta"]["samples"], *rec["meta"]["feeds"])) else ["被改过"])
    n["历史"] += len(rec["meta"]["samples"])
    say("非有限数", finite(rec, st.walk(saw)["held"]))
    n["坏数"] += 1
    bad += alone(rec, saw, n)
    say("摆场景", st.placed_check(rec, angles) + ([] if rec["meta"]["placed"] == partner["meta"]["placed"] else ["和 J 的不同"]))
    n["摆场景"] += 1
    return {"n": n, "bad": bad, "saw": saw}


def matched(rec, x, w, commit):
    """J 的这一局是不是该配的：同场景、同编号、该是的做法，有真轨迹，在 J 那个提交上跑的 → 问题。"""
    m = rec["meta"]
    if m.get("nowhere"):
        return ["只有挪不成的说明，没有轨迹"]
    want = {"layout": x["layout"], "way": w, "instr": x["instr"], "episode": x["episode"], "seed": x["seed"], "start": x["start"], "file": x[w].split("/", 1)[1], "batch": x[w].split("/", 1)[0], "git_commit": commit, "git_dirty": False}
    return [f"{k} 不对" for k, v in want.items() if m.get(k) != v]


def group(lines, K, J, commit, th, angles, feeds):
    """同一个编号的几局一起核，遇到不过的接着核完。K、J：{文件名: 记录}，没有的不在里面。feeds(看到的那一份) → (喂的五样和另拼的不同的, 比了几次)。
    → {n：各核了多少, bad：[(哪一条, 哪一局, 说明)], row：一行；不齐就是 None}"""
    n, bad, row = Counter(), [], None
    for w, path, x in {(w, x[w], x["layout"]): (w, x[w], x) for x in lines for w in (ALIGN, NOW)}.values():      # 同一个文件给两种场景用，也要各核一次
        if path in J:
            bad += [("对照", path, y) for y in matched(J[path], x, w, commit)]
            n["对照"] += 1
    for x in lines:
        if x["file"] not in K or x[ALIGN] not in J:
            continue
        got = check(K[x["file"]], J[x[ALIGN]], x, th, angles)
        d, many = feeds(got["saw"]) if got["saw"] else ([], 0)
        n.update(got["n"])
        n["采样"] += many
        bad += [(rule, x["file"], y) for rule, y in got["bad"]] + [("喂的五样", x["file"], y) for y in d]
    main_ = [x for x in lines if x["mm"]]
    if all(x["file"] in K and x[ALIGN] in J and x[NOW] in J for x in main_):
        row = row_of(lines[0]["instr"], lines[0]["episode"], main_, {x["cell"]: K[x["file"]] for x in main_}, {f"{x['layout']}_{w}": J[x[w]] for x in main_ for w in (ALIGN, NOW)}, th) if main_ else {}
    return {"n": n, "bad": bad, "row": row}


OWED = {"偏 0 逐位": "偏 0 的，和 J 整条逐位比（局）", "起始": "起始状态，和 J 逐字节比（局）", "随机流": "随机流，和 J 按第几次采样比（局）", "七样": "七样各偏多少，和重新生成的比（局）", "量": "每次量偏差，真的、看到的（次）", "想挪": "两次停想挪多少（次）",
        "历史": "真的历史（次采样）", "采样": "喂给模型的五样（次采样）", "坏数": "非有限数（局）", "局": "一局自己前后对得上，停在哪、第二次挪都照设计另推（局）", "挪手": "挪手的账（次）", "摆场景": "摆场景（局）", "对照": "J 的对照，是不是该配的那一局（局）", "逐局": "另写的脚本，逐局比（局）"}


def owed(lines):
    """只看登记的清单，该核几局。次数那几样要看记录，另数。"""
    n = len(lines)
    return Counter({"偏 0 逐位": sum(x["mm"] == 0 for x in lines), **dict.fromkeys(("起始", "随机流", "七样", "坏数", "局", "摆场景"), n), "对照": len({x[w] for x in lines for w in (ALIGN, NOW)}), "逐局": sum(x["mm"] > 0 for x in lines) + len({x[w] for x in lines if x["mm"] for w in (ALIGN, NOW)})})


# ======================================================================
# 一支一份、一个编号一行
# ======================================================================
def facts(rec):
    """J 的 facts，另加每次停想挪、实际挪了多少的两个分量（毫米）。都用真的位置。"""
    return dict(st.facts(rec), wants=[(1000 * np.array(y["want"])).tolist() for y in rec["meta"]["moves"]], gots=[(1000 * np.array(y["got"])).tolist() for y in rec["meta"]["moves"]])


def hand(rec, partner, f, g, B, x):
    """手偏的比例：各取第一次合爪以前那一帧，手的水平位置相减，投到要抓的偏的方向上，除以偏了多少；有一局没合过爪 → 一句原因。"""
    if f["close"] is None or g["close"] is None:
        return st.NO_CLOSE
    b = B[ORDER.index(ENDS[x["instr"]][0])]
    return float((rec["state_eef_pos"][f["close"] - 1, :2] - partner["state_eef_pos"][g["close"] - 1, :2]) @ b / (b @ b))


def row_of(k, e, lines, K, J, th):
    """一个编号一行。K：{格: 记录}，J：{支: 记录}。偏 0 的不进来。"""
    arms = {**{w: facts(r) for w, r in J.items()}, **{x["cell"]: facts(K[x["cell"]]) for x in lines if x["mm"]}}
    ratio = {x["cell"]: hand(K[x["cell"]], J["here_align"], arms[x["cell"]], arms["here_align"], aim(x, th), x) for x in lines if x["mm"] and x["layout"] == "here" and x["blur"] != "goal"}
    return {"instr": k, "episode": e, "start": e % ad.STARTS, "arms": arms, "hand": ratio}


STEP_NAMES = ("拿起来", "第一次合爪", "第一次张爪", "第二次挪", "手里的第一次碰到目的地", "机器人第一次碰到目的地", "做没做成", "没做成的是哪样", "掉没掉", "碰倒了几样", "停了几次", "几次没到位", "想挪多少", "实际挪了多少", "放手时离目的地多远", "手偏的比例")


def steps_of(rows):
    """逐局的步号、想挪多少、数出来是什么，另写的脚本要一个一个对上 → {支 #几 编号: […]}，次序照 STEP_NAMES。"""
    out = {}
    for r in rows:
        for w, x in r["arms"].items():
            out[f"{w} #{r['instr']} {r['episode']}"] = [x["lift"], x["close"], x["leave"], x["second"], x["held hit"], x["robot hit"], x["success"], x["kind"], x["fell"], len(x["bump"]), len(x["moves"]), sum(not y["near"] for y in x["moves"]), sum(x["wants"], []), sum(x["gots"], []), x["gap"], r["hand"].get(w)]
    return out


# ======================================================================
# 判据
# ======================================================================
def cells(lines):
    """{格: (场景, 哪些看偏, 几毫米, 哪几条, 每条几个编号)}，照登记的清单。"""
    out = {}
    for x in lines:
        if x["mm"]:
            out.setdefault(x["cell"], (x["layout"], x["blur"], x["mm"], Counter()))[3][x["instr"]] += 1
    return {c: (a, b, mm, tuple(sorted(n)), max(n.values())) for c, (a, b, mm, n) in out.items()}


def picks():
    return np.random.default_rng(SEED_DRAW).integers(0, ad.STARTS, (DRAWS, 11, ad.STARTS))


def low_exact(rows, a, b, pick, ks, most):
    """a − b 的区间下界，百分点，精确分数：每个起点一样多局，重抽一次的平均 = 整数 ÷ 固定的局数；排好序取 2.5% 那一点，和 np.quantile 一样线性插值，只是全用分数。"""
    total = np.zeros(len(pick), np.int64)
    for k in ks:
        g = st.won(rows, a, b, k, most)
        many = np.bincount([s for s, _, _ in g], minlength=ad.STARTS)
        if len(g) != most or len(set(many.tolist())) != 1:
            raise ValueError("有的起点局数不一样多，不能照登记 n 算")
        total += np.bincount([s for s, _, _ in g], [x - y for _, x, y in g], ad.STARTS).astype(np.int64)[pick[:, k]].sum(1)
    v, at = np.sort(total), Fraction(1, 40) * (len(pick) - 1)
    i = int(at)
    return 100 * (int(v[i]) + (at - i) * (int(v[min(i + 1, len(v) - 1)]) - int(v[i]))) / Fraction(most * len(ks))


def judge(rows, C, pick):
    """每一档七项 → {档: [{名称, 格, 哪几条, 下界, 精确的下界, 线, 过没过}]}。"""
    out = {}
    for mm in LEVELS:
        items = []
        for name, a, line, split in (("原位等权", "here", LINES["原位等权"], False), ("原位每条", "here", LINES["原位每条"], True), ("挪了要抓的等权", "thing", LINES["挪了要抓的等权"], False), ("挪了目的地等权", "goal", LINES["挪了目的地等权"], False)):
            c = f"{a}_all{mm}"
            _, _, _, ks, n = C[c]
            for some in [(k,) for k in ks] if split else [ks]:
                low = low_exact(rows, c, f"{a}_now", pick, some, n)
                items.append({"name": f"原位，#{some[0]}" if split else {"here": "原位，四条等权", "thing": "挪了要抓的，三条等权", "goal": "挪了目的地，两条等权"}[a], "cell": c, "instr": list(some), "low": [low.numerator, low.denominator], "line": line, "ok": low > line})
        out[mm] = items
    return out


def highest(J):
    """从 10 起连续通过的最高实测档；一档都没有是 None。"""
    top = None
    for mm in LEVELS:
        if not all(x["ok"] for x in J[mm]):
            break
        top = mm
    return top


def ratio(rows, c, ks, n, pick):
    """手偏的比例：每条先平均，再等权；区间按起点整簇重抽 → {each: {k: …}, mean, ci}。"""
    each, draws = {}, []
    for k in ks:
        P = [(r["start"], r["hand"][c]) for r in rows if r["instr"] == k and r["episode"] < n and c in r["hand"]]
        use = [(s, v) for s, v in P if not isinstance(v, str)]
        v, s = np.array([v for _, v in use]), np.array([s for s, _ in use], int)
        d = st.boot(v, s, pick[:, k]) if len(v) else np.full(len(pick), np.nan)
        draws.append(d)
        each[k] = {"all": len(P), "n": len(use), "starts": len(set(s.tolist())), "missing": len(P) - len(use), "mean": float(v.mean()) if len(v) else None, "ci": np.quantile(d, [0.025, 0.975]).tolist() if len(v) else None}
    means = [x["mean"] for x in each.values()]
    return {"each": each, "mean": None if None in means else float(np.mean(means)), "ci": None if None in means else np.quantile(np.mean(draws, axis=0), [0.025, 0.975]).tolist(), **{x: sum(v[x] for v in each.values()) for x in ("all", "n", "missing")}}


def tests(rows, C):
    pick = picks()
    P = {}
    for c, (a, _, _, ks, n) in C.items():
        P[f"{c} − 现在"], P[f"{c} − 对准"] = (st.contrast(rows, c, f"{a}_{w}", pick, ks, n) for w in (NOW, ALIGN))
        if a != "here":
            few = SCALE.get(FIFTY, FIFTY)
            P[f"{c} − 现在，前 50"], P[f"{c} − 对准，前 50"] = (st.contrast(rows, c, f"{a}_{w}", pick, ks, few) for w in (NOW, ALIGN))
    ks, n = C["here_thing20"][3:]
    P["只偏要抓的 − 只偏目的地"] = st.contrast(rows, "here_thing20", "here_goal20", pick, ks, n)
    J = judge(rows, C, pick)
    return {"pairs": P, "seven": J, "ok": {mm: all(x["ok"] for x in J[mm]) for mm in LEVELS}, "highest": highest(J), "hand": {c: ratio(rows, c, ks, n, pick) for c, (a, b, _, ks, n) in C.items() if a == "here" and b != "goal"}}


half, nine = st.half_of, st.nine_of


def describe(rows, C):
    """每一格每条指令，K 和 J 的同样编号各一份：{"格 #几": {K: …, 对准: …, 现在: …}}。"""
    out = {}
    for c, (a, _, _, ks, n) in C.items():
        for k in ks:
            R = [r for r in rows if r["instr"] == k and r["episode"] < n]
            out[f"{c} #{k}"] = {}
            for name, w in (("看偏", c), ("对准", f"{a}_align"), ("现在", f"{a}_now")):
                g = [r["arms"][w] for r in R]
                y = {"n": len(g), "won": sum(x["success"] for x in g), **{f"kind {z}": sum(x["kind"] == z for x in g) for z in st.KINDS}, "bump": sum(bool(x["bump"]) for x in g), "gap": half([x["gap"] for x in g if x["gap"] is not None]), "gap nine": nine([x["gap"] for x in g if x["gap"] is not None])}
                for z in ("thing", "goal") if name != "现在" else ():
                    v = [q for x in g for q in x["moves"] if q["which"] == z]
                    y[z] = {"n": len(v), "far": sum(not q["near"] for q in v), "want": half([q["want"] for q in v]), "got": half([q["got"] for q in v]), "miss": half([q["miss"] for q in v]), "miss most": max((q["miss"] for q in v), default=None)}
                out[f"{c} #{k}"][name] = y
    return out


def predictions(T, D):
    """按点估计、不舍入判，区间含两端；两件事连着写的都对才算成立（登记 l）。→ [[谁, 内容, 数, 判定]]"""
    d = {k: 100 * Fraction(*v["exact"]) for k, v in T["pairs"].items()}
    E = {k: 100 * Fraction(*v["exact"]) for k, v in T["pairs"]["here_all20 − 现在"]["each"].items()}
    ok, say = T["ok"], lambda x: "成立" if x else "不成立"
    within = lambda v, a, b: v is not None and Fraction(a) <= Fraction(v) <= Fraction(b)
    num, seven = lambda v: f"{float(v):+.2f}", lambda mm: f"七项{'全过' if ok[mm] else '没有全过'}"
    here = {mm: d[f"here_all{mm} − 现在"] for mm in LEVELS}
    r10 = T["hand"]["here_all10"]["mean"]
    shown = "—" if r10 is None else f"{r10:.3f}"
    five = sum(not x["ok"] for x in T["seven"][15] if x["cell"].startswith("here"))
    a, b = (D["here_all20 #7"][w] for w in ("看偏", "对准"))
    up = Fraction(a["kind 没拿起来"], a["n"]) > Fraction(b["kind 没拿起来"], b["n"])
    least = [k for k, v in E.items() if v == min(E.values())]
    thing, goal, one_, two = d["thing_all20 − 现在"], d["goal_all20 − 现在"], d["here_thing20 − 现在"], d["here_goal20 − 现在"]
    both = d["只偏要抓的 − 只偏目的地"]
    return [["Claude 1", "10 毫米七项全过，原位等权差在 0～+4.5 之间", f"{num(here[10])}，{seven(10)}", say(ok[10] and within(here[10], 0, "9/2"))],
            ["Claude 2", "15 毫米七项全过，原位等权差在 −3～+3 之间", f"{num(here[15])}，{seven(15)}", say(ok[15] and within(here[15], -3, 3))],
            ["Claude 3", "20 毫米没过，原位等权差在 −12～−2 之间", f"{num(here[20])}，{seven(20)}", say(not ok[20] and within(here[20], -12, -2))],
            ["Claude 4", "原位 20 毫米，和现在比掉得最多的是 #1 或 #9", "，".join(f"#{k} {num(v)}" for k, v in E.items()), say(bool({1, 9} & set(least)))],
            ["Claude 5", "看偏 20 毫米，和现在比：挪了要抓的 +36～+54，挪了目的地 +45～+64", f"{num(thing)}，{num(goal)}", say(within(thing, 36, 54) and within(goal, 45, 64))],
            ["Claude 6", "原位 20 毫米，和现在比：只偏要抓的 −6～+1，只偏目的地 −5～+3", f"{num(one_)}，{num(two)}", say(within(one_, -6, 1) and within(two, -5, 3))],
            ["Claude 7", "原位 10 毫米，手偏的比例四条平均在 0.95～1.08 之间", shown, say(within(r10, "19/20", "27/25"))],
            ["Astra 1", "原位全偏 10 对原位现在，等权 −3～+3", num(here[10]), say(within(here[10], -3, 3))],
            ["Astra 2", "15 同口径 −9～−1，原位五项至少一项不过", f"{num(here[15])}，不过的 {five} 项", say(within(here[15], -9, -1) and five > 0)],
            ["Astra 3", "20 同口径 −22～−6，#7 没提起的比例高于 J 原位对准", f"{num(here[20])}，{a['kind 没拿起来']}/{a['n']} 对 {b['kind 没拿起来']}/{b['n']}", say(within(here[20], -22, -6) and up)],
            ["Astra 4", "移位 20 对同布局现在，挪要抓的 +25～+51，挪目的地 +33～+61", f"{num(thing)}，{num(goal)}", say(within(thing, 25, 51) and within(goal, 33, 61))],
            ["Astra 5", "原位 20 只偏要抓的对比只偏目的地，等权差 −10～+2", num(both), say(within(both, -10, 2))],
            ["Astra 6", "原位全偏 10，合爪前手偏投影四条等权 0.85～1.10", shown, say(within(r10, "17/20", "11/10"))]]


def reading(T):
    """第 7 节，事先说好怎么读。→ [[看到什么, 怎么读]]"""
    top, out = T["highest"], []
    if top is None:
        out.append(["10 毫米就没过", "没达标，先不装。写明是七项里哪一项，差多少"])
    elif top == 20:
        out.append(["三档都过", "最高实测档是 20 毫米，再大没有测"])
    else:
        out.append([f"{'、'.join(str(x) for x in LEVELS if x <= top)} 过，{LEVELS[LEVELS.index(top) + 1]} 没过", f"连续通过的最高实测档是 {top} 毫米"])
    for mm in LEVELS:
        bad = [x for x in T["seven"][mm] if not x["ok"]]
        if any(x["cell"].startswith("here") for x in bad):
            out.append([f"{mm} 毫米，没过的有原位的", "未能排除超出允许的损失，不能写成“证明了它添乱”，看区间。可以起草“偏得不多就不挪”"])
        if any(not x["cell"].startswith("here") for x in bad):
            out.append([f"{mm} 毫米，没过的有挪了的", "未能确认它仍比 J 同场景的现在强，不能写成“帮不上忙”，看区间"])
        alone = [x["instr"][0] for x in bad if len(x["instr"]) == 1]
        if alone and T["seven"][mm][0]["ok"]:
            out.append([f"{mm} 毫米，等权过，有一条自己没过", f"这一档算没过：{'、'.join(f'#{k}' for k in alone)}"])
        r = T["hand"][f"here_all{mm}"]["mean"]
        if r is not None and r < SHY:
            out.append([f"{mm} 毫米，手偏的比例小于 0.9", "结论照下，手偏得比看偏的少，可能是它自己补了，也可能是接触"])
        if r is not None and r > BOLD:
            out.append([f"{mm} 毫米，手偏的比例大于 1.1", "结论照下，手偏得更多，查是不是接触推的"])
    return out


def report(rows, lines):
    C = cells(lines)
    T, D = tests(rows, C), describe(rows, C)
    return {"tests": T, "arms": D, "predictions": predictions(T, D), "read": reading(T), "cells": {c: list(v) for c, v in C.items()}}


def numbers(rep):
    """报表里的数，摊平成 {名字: 数}：另写的脚本从原始记录重算，要全都对得上。"""
    T, out = rep["tests"], {}
    out["最高实测档"] = T["highest"]
    for mm, items in T["seven"].items():
        out[f"{mm} 毫米全过"] = T["ok"][mm]
        for x in items:
            out |= {f"{mm} 毫米 {x['name']} 下界": x["low"], f"{mm} 毫米 {x['name']} 过没过": x["ok"]}
    for p, v in T["pairs"].items():
        out |= {f"{p} {x}": v[x] for x in ("n", "a", "b", "lost", "won", "diff")} | {f"{p} lo": v["ci"][0], f"{p} hi": v["ci"][1]}
        for k, c in v["each"].items():
            out |= {f"{p} #{k} {x}": c[x] for x in ("n", "a", "b", "lost", "won", "diff", "p")} | {f"{p} #{k} lo": c["ci"][0], f"{p} #{k} hi": c["ci"][1]}
    ends = lambda c: {"lo": c[0], "hi": c[1]} if c else {"lo": None, "hi": None}
    for c, v in T["hand"].items():
        out |= {f"手偏 {c} {x}": v[x] for x in ("all", "n", "missing", "mean")} | {f"手偏 {c} {x}": y for x, y in ends(v["ci"]).items()}
        for k, y in v["each"].items():
            out |= {f"手偏 {c} #{k} {x}": y[x] for x in ("all", "n", "starts", "missing", "mean")} | {f"手偏 {c} #{k} {x}": z for x, z in ends(y["ci"]).items()}
    for n, v in rep["arms"].items():
        for w, y in v.items():
            for x, z in y.items():
                out |= {f"{n} {w} {x} {q}": r for q, r in z.items()} if isinstance(z, dict) else {f"{n} {w} {x}": z}
    return out | {f"预测 {w}": v for w, _, _, v in rep["predictions"]}


# ======================================================================
# 报表
# ======================================================================
def name(c):
    a, rest = c.split("_")
    b, mm = re.match(r"([a-z]+)(\d+)", rest).groups()
    return f"{SAY[a]}·{SAY_BLUR[b]} {mm}"


def lines(rep):
    T, D, C, out = rep["tests"], rep["arms"], rep["cells"], []
    P, mark, short = T["pairs"], lambda b: "过" if b else "**没过**", lambda k: f"#{k} {SHORT[k]}"
    pct, ci, one_ = lambda v: f"{100 * v:+.1f}", lambda c: f"{100 * c[0]:+.1f}～{100 * c[1]:+.1f}", lambda v: "—" if v is None else f"{v:.1f}"
    three = lambda v: "—" if v is None else f"{v:.3f}"
    top = T["highest"]
    # 结论
    names = [x["name"] for x in T["seven"][LEVELS[0]]]
    out += ["## 每一档七项各过没过", "", f"**连续通过的最高实测档：{'没有，10 毫米就没过' if top is None else f'{top} 毫米'}。**", "",
            *hs.table(["", *(f"{mm} 毫米" for mm in LEVELS)], [[n, *(mark(T["seven"][mm][i]["ok"]) for mm in LEVELS)] for i, n in enumerate(names)] + [["七项全过", *(mark(T["ok"][mm]) for mm in LEVELS)]])]
    body = []
    for mm in LEVELS:
        for x in T["seven"][mm]:
            v = P[f"{x['cell']} − 现在"]
            v = v["each"][x["instr"][0]] if len(x["instr"]) == 1 else v
            body.append([f"{mm} 毫米，{x['name']}", v["n"], f"{v['a']} / {v['b']}", pct(v["diff"]), ci(v["ci"]), f"{float(Fraction(*x['low'])):+.2f}", x["line"], mark(x["ok"])])
    out += ["## 七项的数：对准（看偏）− J 同一场景的现在，百分点", "", "过没过拿没有取整的下界判，正好等于线算没过。没过只说明没达标，不等于证明了有害。", "", *hs.table(["", "几对", "看偏 / 现在做成", "差", "95% 区间", "下界", "要高于", ""], body)]
    # 主表并列
    cell = lambda v: [v["n"], f"{v['a']} / {v['b']}", pct(v["diff"]), ci(v["ci"]), v["lost"], v["won"]]
    head = ["", "几对", "前者 / 后者做成", "差（百分点）", "95% 区间", "丢几个", "救回几个"]
    out += ["## 主表：和 J 的现在、J 的对准并列比（等权）", "", "右边一列直接回答看偏让对准自己丢了多少，只描述。", "",
            *hs.table(["", "看偏 − 现在", "95% 区间", "看偏 − 对准", "95% 区间"], [[name(c), pct(P[f"{c} − 现在"]["diff"]), ci(P[f"{c} − 现在"]["ci"]), pct(P[f"{c} − 对准"]["diff"]), ci(P[f"{c} − 对准"]["ci"])] for c in C])]
    # 三件事
    H = T["hand"]
    out += ["## 三件事分开报：弄偏了没有、手偏了多少、做成了没有", "", "**弄偏了没有**是核对，见上面那张表：七样各偏多少、量的时候看到的、两次停想挪多少，都过了才有这份报表。", "",
            "**手偏了多少**只用来解释：各取第一次合爪以前那一帧，手的位置减 J 同编号的原位对准，投到要抓的偏的方向上，除以偏了多少。1 是偏得和看偏的一样多。只偏要抓的那格只描述。", "",
            *hs.table(["", "比例", "95% 区间", "有效几对", "几个起点", "缺多少"], [row for c, v in H.items() for row in [[f"**{name(c)}，四条等权**", three(v["mean"]), "—" if v["ci"] is None else f"{v['ci'][0]:.3f}～{v['ci'][1]:.3f}", v["n"], "", v["missing"]], *([short(k), three(y["mean"]), "—" if y["ci"] is None else f"{y['ci'][0]:.3f}～{y['ci'][1]:.3f}", y["n"], y["starts"], y["missing"]] for k, y in v["each"].items())]]), "**做成了没有**，见判据和下面的表。", ""]
    # 每条指令
    ks = (1, 2, 7, 9)
    out += ["## 每条指令每一格做成多少", "", "J 的两列取同样的编号。", "", *hs.table(["", *(short(k) for k in ks)], [[f"{name(c)}：看偏 / 对准 / 现在", *(" / ".join(f"{D[f'{c} #{k}'][w]['won']}" for w in ("看偏", "对准", "现在")) + f"，共 {D[f'{c} #{k}']['看偏']['n']}" if f"{c} #{k}" in D else "" for k in ks)] for c in C])]
    out += ["## 每条指令的差（只描述，没有做多重比较校正；判据用到的那几个见上面）", "", *hs.table([*head, "McNemar"], [[f"{name(p.split(' − ')[0])} − {p.split(' − ')[1]}，{short(k)}", *cell(c), f"{c['p']:.4f}"] for p, v in P.items() if "前 50" not in p and not p.startswith("只偏") for k, c in v["each"].items()])]
    # 没做成的
    K = st.KINDS
    out += ["## 没做成的分四样，放手时离目的地多远", "", "J 的取同样的编号。放手时的距离用真的位置。", "", *hs.table(["", "", "几局", "没做成", *K, "放手时，中位 / 九成（毫米）"], [[f"{name(q.split(' #')[0])}，{short(int(q.split('#')[1]))}" if w == "看偏" else "", w, x["n"], x["n"] - x["won"], *(x[f"kind {z}"] for z in K), f"{one_(x['gap'])} / {one_(x['gap nine'])}"] for q, v in D.items() for w, x in v.items()])]
    out += ["## 每次挪手（毫米，中位）；没挪到位的", "", *hs.table(["", "", "对着", "几次", "想挪", "实际挪", "差：中位 / 最大", "40 步没到位"], [[f"{name(q.split(' #')[0])}，{short(int(q.split('#')[1]))}" if (w, z) == ("看偏", "thing") else "", w, {"thing": "要抓的", "goal": "目的地"}[z], y["n"], one_(y["want"]), one_(y["got"]), f"{one_(y['miss'])} / {one_(y['miss most'])}", y["far"]] for q, v in D.items() for w, x in v.items() if w != "现在" for z in ("thing", "goal") for y in [x[z]]])]
    out += ["## 碰到别的东西：别的东西挪了 2 厘米以上或者倒了，几局", "", *hs.table(["", *(short(k) for k in ks)], [[f"{name(c)}：看偏 / 对准 / 现在", *(" / ".join(str(D[f"{c} #{k}"][w]["bump"]) for w in ("看偏", "对准", "现在")) + f"，共 {D[f'{c} #{k}']['看偏']['n']}" if f"{c} #{k}" in D else "" for k in ks)] for c in C])]
    # 两端、共同的前 50
    ends = [("只偏要抓的 − 对准", P["here_thing20 − 对准"]), ("只偏目的地 − 对准", P["here_goal20 − 对准"]), ("只偏要抓的 − 现在", P["here_thing20 − 现在"]), ("只偏目的地 − 现在", P["here_goal20 − 现在"]), ("只偏要抓的 − 只偏目的地", P["只偏要抓的 − 只偏目的地"])]
    out += ["## 只偏一端：原位 20 毫米，同一批编号，等权", "", "全都偏的那格还多了另外五样，三格相减不算“两端一起的效果”。", "", *hs.table(head, [[n, *cell(v)] for n, v in ends])]
    out += ["## 挪了的三档，共同的前 50 个编号，等权", "", *hs.table(head, [[f"{name(p.split(' − ')[0])} − {p.split(' − ')[1].split('，')[0]}", *cell(v)] for p, v in P.items() if "前 50" in p])]
    out += ["## 预测", "", *hs.table(["", "内容", "数", "判定"], rep["predictions"]), "## 照第 7 节怎么读", "", *hs.table(["看到什么", "怎么读"], rep["read"])]
    return out


if __name__ == "__main__":
    from cerebel.evaluation import blur_synth
    blur_synth.main()
