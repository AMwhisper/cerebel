"""边走边对（N）的核对、数法、四条判据、预测、报表（设计见 docs/gen2/walk.md 第 5～8 节和登记）。只用 numpy，离线读逐步记录，不载入中间层；只有 feeds 要用 torch 拼五样，叫到的时候才载入。

和跑批那边分开写的，都不从 walk_design 取：
registered  该跑哪些：规模、编号从设计原文读；对照的旧记录在哪，照 J 的目录写法
replay      从偏差、策略原来的命令、真的状态，照登记写死的次序把每一列重算一遍
arm         一支一份：事件照 J 的读法（align_stats.facts），另加用了几步、途中碰倒、两段接触、账到了没有
spread      区间：每次重抽、每一格都是整数的分子、分母，格与格等权，全用分数做；判过不过线拿的就是它
时间：环境步从 1 数，按步的数组第 s 步在第 s − 1 行，状态的第 s 行是第 s 步执行之后，第 0 行是起始。
"""
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import align_stats as st
from cerebel.evaluation import blur_stats as bt
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation.align_design import ALIGN, GOAL, HERE, NOW, STOP, THING
from cerebel.evaluation.follow import mcnemar_exact

DOC = Path(__file__).resolve().parents[3] / "docs/gen2/walk.md"
J, J_COMMIT = "runs/gen2_align", "d2c9e75"                          # 旧记录在哪，在哪个提交上跑的
WALK, OFF, AGAIN = "walk", "off", "again"
INSTR = (1, 2, 7, 9)                                                # 重抽表第二维的次序
SCALE = {}                                                          # 缩小的假批次才用：{设计里的个数或编号: 缩小以后的}
HALF = 200                                                          # J 挪了的每格有几个旧的；对"现在"、照 J 的三条线也只用这些
RATE, STAY, GONE = 0.27, 0.6, 0.4                                   # 多发 1 米手最后多走几米；每步留着几成没走，走掉几成
ONE, TOP_UP, LITTLE = RATE * 0.05, 0.4, 1e-9                        # 命令 1 是几米；每步最多多发多少；还欠不到几米就不加了
CLOSE_ENOUGH, FAR, TIGHT, COARSE = 0.001, 5.0, 1e-12, 0.002         # S 到了：米；预测 5 的线：毫米；B = S + 1.5 w 的容差；控制器的目标粗查：米
SUB, LATE, EXACT = 25, 2, 1e-12                                     # 补充（2026-12-28，数据跑完、看成败以前加的）：一步几个小拍；记录里的手早几个小拍；目标和手差不到几米（1e-9 毫米）
SEED_DRAW, DRAWS = 20270702, 10_000
LINE = {"一": -5, "二": -5, "三": -3, "四": 2}                       # 四条的线，百分点
SIDE = -15.0                                                        # 酒瓶：往 −y 挪几毫米以上单列
SAY = {WALK: "边走边对", ALIGN: "对准", NOW: "现在", STOP: "只停"}
PLACE = {HERE: "原位", THING: "挪抓", GOAL: "挪放"}
SHORT = {1: "碗放炉子", 2: "酒瓶放柜顶", 7: "奶酪放碗里", 9: "碗放盘子"}
CELLS = (*((HERE, k) for k in INSTR), (THING, 1), (THING, 2), (THING, 7), (GOAL, 7), (GOAL, 9))
FIVE = ("摆不成", "没合过爪", "合了没拿起来", "拿起来没张过爪", "拿起来又张过爪")
FIXED = {"柜子": "wooden_cabinet_1_", "酒架": "wine_rack_1_", "炉子": "flat_stove_1_"}
OTHER, TARGET, TABLE_ = "别的东西", "目的地", "桌子"
BY_ARM = (*FIXED, OTHER)                                            # 手臂和爪子碰着的，分四样
BY_HELD = {1: (*FIXED, OTHER, TABLE_), 9: (*FIXED, OTHER, TARGET, TABLE_), 7: (TARGET,), 2: (OTHER,)}      # 手里的东西碰着的，记录里有的；#1 的目的地在炉子上，归炉子；#7 只有碗（目的地），#2 只有碗（别的东西）
NEVER_CLOSED, NEVER_LIFTED = "没合过爪", "没拿起来过"
KNOWN = {"碰倒": {"here #1": (11, 27), "here #2": (0, 0), "here #7": (24, 24), "here #9": (12, 22), "thing #1": (17, 23), "thing #2": (1, 8), "thing #7": (14, 20), "goal #7": (12, 13), "goal #9": (4, 11)}, "碰倒合起来": (95, 148, 53), "酒瓶": (200, 62, 38), "第二段是空的": 3,
         "原位·现在五类": (0, 3, 77, 60, 1460), "#7 第二段碰着碗": (333, 84), "开度不够": ((2, 50), (2, 219))}      # 先拿旧记录对自己的数法（登记，核对的规矩 9；w）
FULL = ("fed_hand", "fed_things", "fed_sites")
COLUMNS = ("walk_raw", "walk_u", "walk_a", "walk_B", "walk_w", "walk_S", "walk_over", "walk_sent")
EXTRA = ("walk", "calls")                                           # meta 里新加的
SKIP = ("git_commit", "batch", "seconds", "pid")
cell_of = lambda a, k: f"{a} #{k}"
name = lambda a, k: f"{PLACE[a]} #{k} {SHORT[k]}"


# ======================================================================
# 该跑哪些
# ======================================================================
def registered(text=None):
    """→ [{path, batch, file, layout, way, instr, episode}]。"""
    text = text or DOC.read_text()
    part = text[text.index("## 4. 跑什么"): text.index("## 5. 怎么算")]
    num, small = lambda s: int(s.replace(",", "")), lambda n: SCALE.get(n, n)
    ks = lambda s: tuple(int(x) for x in re.findall(r"#(\d+)", s))
    rows = {a: re.search(rf"\| {w} \| ([#\d、]+) \| 各 (\d+) \| 旧，(?:各 (\d+)|前 (\d+)；\*\*新补后 (\d+)\*\*) \|", part).groups() for a, w in ((HERE, "原位"), (THING, "挪了要抓的"), (GOAL, "挪了目的地"))}
    out = [one("walk", a, WALK, k, e) for a, (who, each, *_) in rows.items() for k in ks(who) for e in range(small(num(each)))]
    out += [one("align", a, ALIGN, k, e) for a, (who, each, _, old, more) in rows.items() if more for k in ks(who) for e in range(small(num(old)), small(num(old)) + small(num(more)))]
    off, few, again, ids = re.search(r"关着的 (\d+) 局（原位，每条前 (\d+) 个）；J 的对准重跑 (\d+) 局，挪了的五格各取 ([\d、]+) 号", part).groups()
    moved = [(a, k) for a in (THING, GOAL) for k in ks(rows[a][0])]
    out += [one("off", HERE, NOW, k, e) for k in ks(rows[HERE][0]) for e in range(small(num(few)))]
    out += [one("again", a, ALIGN, k, small(int(e))) for a, k in moved for e in ids.split("、")]
    want = {"walk": num(re.search(r"边走边对 ([\d,]+) 局", part).group(1)), "align": num(re.search(r"补 J 的对准 ([\d,]+) 局", part).group(1)), "off": num(off), "again": num(again)}
    if not SCALE and dict(Counter(x["batch"] for x in out)) != want:
        raise ValueError("设计里的局数对不上")
    return out


def one(batch, layout, way, k, e):
    file = f"steps/{layout}_{way}_i{k:02d}_ep{e:03d}.npz"
    return {"path": f"{batch}/{file}", "batch": batch, "file": file, "layout": layout, "way": way, "instr": k, "episode": e}


def old_path(layout, way, k, e):
    """J 的旧记录；没有的是 None。"""
    many = {(HERE, NOW): None, (HERE, ALIGN): None, (HERE, STOP): HALF, (THING, NOW): HALF, (THING, ALIGN): HALF, (GOAL, NOW): HALF, (GOAL, ALIGN): HALF}[layout, way]      # #7 挪放的现在有 400 个，也只用前 200（登记 m）
    return None if many is not None and e >= many else f"{J}/{'here' if layout == HERE else 'moved'}/{one('', layout, way, k, e)['file']}"


def by_id(lines):
    out = {}
    for x in lines:
        out.setdefault((x["instr"], x["episode"]), []).append(x)
    return list(out.values())


# ======================================================================
# 核对：每条问题 = (哪一条, 说明)，说明里不带数值
# ======================================================================
RULES = ("长度", "整局逐位相同", "起点", "摆场景", "命令和账", "送进环境的", "控制器的目标粗查", "什么时候换、什么时候不加", "策略原来的超过 ±1", "喂的五样", "真的历史、当前状态", "和现在比三样", "随机流", "停", "采样", "非有限数", "自己前后")


def replay(rec, on):
    """从偏差、策略原来的、真的状态重算 → {列: [T, …], D1, D2: [量过的几次], changed, over, sent, marks: [每一行状态的 (S, o)], adding, full, cut}。"""
    raw, at, to, up, q, zero = rec["walk_raw"], st.spot(rec, THING), st.spot(rec, GOAL), st.rise(rec), rec["state_gripper_qpos"], np.zeros(2)
    old, T, wide = [np.array(v) for v in ad.JOBS[rec["meta"]["instr"]].old], len(raw), q[:, 0] - q[:, 1]
    D1, D2 = at[0] - old[0], [to[0] - old[1]]
    out = {c: np.zeros((T, 2)) for c in ("u", "a", "B", "w", "S")} | {c: np.zeros(T, bool) for c in ("over", "adding", "full", "cut")} | {"sent": raw.astype(np.float64)}
    B, w, S, o, aim, changed, over = zero, zero, zero, D1, D1, None, None
    marks = [(S, o)]
    for i in range(T if on else 0):
        if changed is not None and over is None and raw[i, 6] < 0:
            over = i + 1
        lack, a = aim - B, zero
        if over is None and not np.hypot(lack[0], lack[1]) <= LITTLE:
            u = lack / ONE
            size = np.hypot(u[0], u[1])
            out["adding"][i], out["full"][i] = True, size > TOP_UP
            u = u * (TOP_UP / size) if size > TOP_UP else u
            base = np.clip(np.float64(raw[i, :2]), -1, 1)
            go = np.clip(base + u, -1, 1)
            out["cut"][i] = bool((np.abs(base + u) > 1).any())
            a = go - base
            out["u"][i], out["sent"][i, :2] = u, go
        step = ONE * a
        B, w = B + step, STAY * w + GONE * step
        S = S + w
        if changed is not None:
            o = o + w
        elif out["sent"][i, 6] > 0 and up[i + 1] > ad.LIFT and wide[i + 1] >= ad.GRIP_MIN:
            changed = i + 1
            aim = to[i + 1] - old[1]
            D2.append(aim)
        out["a"][i], out["B"][i], out["w"][i], out["S"][i], out["over"][i] = a, B, w, S, over is not None
        marks.append((S, o))
    return out | {"D1": D1, "D2": D2, "changed": changed, "over_at": over, "marks": marks if on else [(zero, zero)] * (T + 1)}


def ledger(rec, x, on):
    """命令、账、送进环境的、什么时候换：和重算的逐位比；再拿控制器收到的目标粗查 → [(哪一条, 说明)]。"""
    m, T, bad, same = rec["meta"], len(rec["action_cmd"]), [], hs.same
    say = lambda rule, what, ok: None if ok else bad.append((rule, what))
    raw, chunk = rec["walk_raw"], rec["walk_chunk"]
    say("命令和账", "策略原来的，不是模型那一口的对应行", raw.dtype == chunk.dtype == np.float32 and chunk.shape == (-(-T // ad.CHUNK), ad.CHUNK, 7) and same(raw, chunk.reshape(-1, 7)[:T]))
    for c in ("u", "a", "B", "w", "S"):
        say("命令和账", c, same(rec[f"walk_{c}"], x[c]))
    say("命令和账", "永久不加", same(rec["walk_over"], x["over"]))
    say("命令和账", "B 不等于 S 加 1.5 倍的 w", bool(np.abs(rec["walk_B"] - rec["walk_S"] - 1.5 * rec["walk_w"]).max(initial=0) < TIGHT))
    say("送进环境的", "门口抄的和重算的", same(rec["walk_sent"], x["sent"]))
    say("送进环境的", "门口抄的和记下来的命令", same(rec["walk_sent"], rec["action_cmd"]))
    say("送进环境的", "x、y 以外的五维动过", same(rec["action_cmd"][:, 2:], raw[:, 2:].astype(np.float64)))
    say("送进环境的", "超过顶满", not on or bool((np.abs(rec["walk_sent"][:, :2][x["adding"]]) <= 1).all()))
    say("控制器的目标粗查", "控制器收到的目标差得多", not over_line(rec))
    told = m["walk"]
    say("什么时候换、什么时候不加", "开关、第几步", (told["on"], told["changed"], told["over"]) == (on, x["changed"], x["over_at"]))
    say("什么时候换、什么时候不加", "两个偏差", told["D1"] == x["D1"].tolist() and told["D2"] == [v.tolist() for v in x["D2"]])
    return bad


def over_line(rec):
    """控制器收到的目标粗查：目标 − 出命令时记录里的手，和 0.05 × 实发的前三维，差到了 2 毫米的 → [(第几步, 第几轴, 差几毫米)]。"""
    d = rec["goal_pos"] - rec["state_eef_pos"][:-1] - 0.05 * rec["action_cmd"][:, :3]
    return [(int(i) + 1, int(j), 1000 * float(d[i, j])) for i, j in zip(*np.nonzero(~(np.abs(d) < COARSE)))]


BACK = tuple(f"state_{k}" for k in ("obj_pos", "obj_quat", "site_pos", "fixture_qpos", "eef_pos", "eef_quat", "gripper_qpos"))      # 回放要和记录逐位相同的状态
AXES = ("x", "y", "z（竖直）")


def timing(rec, back):
    """粗查过了线的一局，照记录的命令回放到过线那一步做完（back：{state_*，cmd 发的命令，goal 每一步控制器的目标，hand 每个小拍以前手真的在哪，最后再加做完那一刻的}）。
    三样都满足才是时间差 → (没满足的 [说明], 要列出来的 [(第几步, 哪一轴, 差几毫米, 手最后 LATE 个小拍走了几毫米, 那一步有没有多发)])。一样不满足，后面的照样看。"""
    far, bad, hand, same = over_line(rec), [], back["hand"], hs.same
    n = max((s for s, *_ in far), default=0)
    if not far or len(back["goal"]) != n or hand.shape != (SUB * n + 1, 3) or any(len(back.get(k, ())) != n + 1 for k in BACK):
        return ["回放没有正好到过线那一步做完，或者缺了哪一样"], []
    if not (all(same(back[k], rec[k][:n + 1]) for k in BACK) and same(back["cmd"], rec["action_cmd"][:n]) and same(back["goal"], rec["goal_pos"][:n])):
        bad.append("a. 回放的状态、命令、目标，和记录不是逐位相同")
    at = SUB * np.arange(n)                                         # 每一步出命令那一刻
    if not (np.abs(back["goal"] - 0.05 * back["cmd"][:, :3] - hand[at]) < EXACT).all():
        bad.append("b. 控制器的目标 − 0.05 × 命令，和那一刻真的手对不上")
    if not same(rec["state_eef_pos"][1: n + 1], hand[at + SUB - LATE]):
        bad.append(f"c. 记录里的手，不是那一步结束以前 {LATE} 个小拍的手")
    more = lambda s: bool(rec["walk_a"][s - 1].any())
    return bad, [(s, AXES[j], d, None if s == 1 else 1000 * float(hand[SUB * (s - 1), j] - hand[SUB * (s - 1) - LATE, j]), more(s)) for s, j, d in far]


def feeds(rec, x, vec, names, cfg):
    """off、walk：每一次采样喂的五样，从真的状态和重算的减数另拼，先转成正式的格式再比字节和摘要 → ([(哪一条, 说明)], 比了几次)。"""
    from cerebel.evaluation.align_replay import KEYS, fed
    m, bad, j = rec["meta"], [], ad.JOBS[rec["meta"]["instr"]]
    objects, sites, F, zero = m["state_objects"], m["state_sites"], m["feeds"], np.zeros(2)
    for i, y in enumerate(F):
        s, frames = y["step"] - 1, []
        away = zero if not m["walk"]["on"] else x["D2"][1] if x["changed"] is not None and x["changed"] <= s else x["D2"][0]
        for r in (max(s - 1, 0), s):
            f = {k: rec[f"state_{k}"][r].copy() for k in KEYS}
            S, o = x["marks"][r]
            f["eef_pos"][:2] = f["eef_pos"][:2] - S
            f["obj_pos"][objects.index(j.thing), :2] = f["obj_pos"][objects.index(j.thing), :2] - o
            for key, n in [("site_pos", sites.index(v)) for v in j.sites] or [("obj_pos", objects.index(j.goal))]:
                f[key][n, :2] = f[key][n, :2] - away
            frames.append(f)
        want = fed(frames, vec, names, cfg)
        d = [k for k in st.FED if y[k] != rs.digest(want[k])]
        d += [k for k, v in zip(FULL, (want["proprio"], want["objects"][..., :3], want["sites"][..., :3])) if len(rec[k]) <= i or rec[k].dtype != v.dtype or rec[k][i].tobytes() != v.tobytes()]
        bad += [("喂的五样", k) for k in d]
    return sorted(set(bad)), len(F)


def fed_check(rec, x, vec, names, cfg):
    """喂的五样 → (问题, 比了几次)。x 是重算的账：off、walk 有；对准没有，照 J 的 feeds_check。"""
    if x is not None:
        return feeds(rec, x, vec, names, cfg)
    from cerebel.evaluation.align_replay import feeds_check
    return sorted({("喂的五样", "对准的，和照 J 另拼的不同") for _ in feeds_check(rec, vec, names, cfg)}), len(rec["meta"]["feeds"])


def truth(rec):
    """采样以前、喂的时候、叫模型以前、以后，真的历史和当前状态都没有被改过。"""
    m, now = rec["meta"], lambda s: rs.digest(*(rec[f"state_{k}"][s - 1] for k in rs.FRAMES))
    bad = [("真的历史、当前状态", w) for w, key in (("采样以前", "samples"), ("喂的时候", "feeds")) if any(y["hist"] != rs.history_digest(rec, y["step"]) for y in m[key])]
    for y in m.get("calls", []):
        h, c = rs.history_digest(rec, y["step"]), now(y["step"])
        bad += [("真的历史、当前状态", w) for w, a, b in (("叫模型以前", "hist", "now"), ("叫模型以后", "hist after", "now after")) if (y[a], y[b]) != (h, c)]
    return sorted(set(bad))


def whole(rec, old, more):
    """整局逐位相同：meta 只除掉提交号、批次名、用时、进程号；more：这次新加的，先核对过，再除掉。"""
    a, b = rec["meta"], old["meta"]
    bad = [k for k in sorted({*rec, *old} - {"meta"} - (set(COLUMNS) | {"walk_chunk"} if more else set())) if k not in rec or k not in old or not hs.same(rec[k], old[k])]
    return [("整局逐位相同", y) for y in bad + [f"meta 的 {k}" for k in sorted({*a, *b} - {*SKIP, *(EXTRA if more else ())}) if k not in a or k not in b or a[k] != b[k]]]


def beside(rec, now):
    """边走边对和同编号的原位·现在比三样 → ([(哪一条, 说明)], 比了几次采样)。"""
    a, b, bad = rec["meta"]["samples"], now["meta"]["samples"], []
    n = min(len(a), len(b))                                         # 先结束的那一支，最后那一口也在里面
    pick = lambda v: [(y["task"], y["noise"]) for y in v[:n]]
    bad += [] if hs.same(rec["fed_hand"][:1], now["fed_hand"][:1]) and rec["meta"]["feeds"][0]["proprio"] == now["meta"]["feeds"][0]["proprio"] else [("和现在比三样", "第一次采样，手那一项")]
    bad += [] if n and [t for t, _ in pick(a)] == [t for t, _ in pick(b)] else [("和现在比三样", "采样在第几个任务步")]
    return bad + ([] if n and [v for _, v in pick(a)] == [v for _, v in pick(b)] else [("和现在比三样", "随机流")]), n


def same_start(a, b):
    """落稳后的状态、挪的向量、试了几个方向，逐位相同。"""
    return [("起点", k) for k in st.same_start(a, b)] + ([] if a["meta"]["placed"] == b["meta"]["placed"] else [("起点", "摆的经过")])


COUNTS = {"整局": "整局逐位相同（局）", "起点": "起点，和同编号同场景的对准比；原位的再和现在比（对）", "摆场景": "摆场景，方向照公式另算的表（局）", "摆不成": "摆不成的说明（份）", "账": "命令和账，逐列重算（局）", "步": "命令和账（步）", "粗查": "控制器收到的目标粗查（局）", "回放": "粗查过了线的，照记录的命令回放（局）", "超过": "策略原来的有没有超过 ±1（局）", "采样": "喂的五样，从真的状态另拼（次采样）", "历史": "真的历史（次采样）", "叫": "叫模型以前、以后，真的历史和当前状态（次采样）",
          "三样": "和原位·现在比三样（局）", "三样 次": "和原位·现在比三样（次采样）", "没停": "没有一步是停着的，自己前后对得上（局）", "对准": "对准的停、每次挪手的账、采样照 J 另推（局）", "随机流": "对准的随机流，和原位·现在同一次采样比（局）", "挪手": "对准每次挪手的账（次）", "坏数": "非有限数（局）", "旧": "旧记录是不是该配的那一局（局）", "逐局": "另写的脚本，逐局比（局）"}


def check(rec, x, partner, table):
    """一局的全部核对，喂的五样除外 → {n：核了多少, bad, x：重算的}。partner：{old：整局要相同的旧记录, starts：起点要相同的几局, now：同编号的原位·现在，关着的不用}。遇到不过的接着核完，只有长度不对的没法往下核。"""
    n, m, on, mine = Counter(), rec["meta"], x["way"] == WALK, x["batch"] in (WALK, OFF)
    T = len(rec["action_cmd"])
    bad = [("长度", y) for y in bt.lengths(rec)] + [("长度", k) for k in COLUMNS if mine and (k not in rec or len(rec[k]) != T)] + [("长度", k) for k in ("walk_chunk", *FULL) if (mine or k in FULL) and (k not in rec or len(rec[k]) != len(m["samples"]))] + [("长度", "有新加的列")] * (not mine and any(k.startswith("walk") for k in rec))
    if bad:
        return {"n": n, "bad": bad, "x": None}
    y = replay(rec, on) if mine else None
    if mine:
        bad += ledger(rec, y, on)
        n.update({"账": 1, "步": T, "粗查": 1})
    if partner.get("old") is not None:
        bad += whole(rec, partner["old"], mine)
        n["整局"] += 1
    for other in partner.get("starts", ()):
        bad += same_start(rec, other)
        n["起点"] += 1
    bad += [("摆场景", v) for v in st.placed_check(rec, table)]
    n["摆场景"] += 1
    act = rec["held"] == 0
    raw = rec["walk_raw"] if mine else rec["action_policy"][act]
    bad += [("策略原来的超过 ±1", "有的步超过")] * bool((np.abs(raw) > 1).any())
    n["超过"] += 1
    bad += truth(rec)
    n["历史"] += len(m["samples"])
    n["叫"] += len(m.get("calls", []))
    if mine and [v["step"] for v in m["calls"]] != [v["step"] for v in m["samples"]]:
        bad.append(("采样", "叫模型的步和采样的步对不上"))
    if on:
        d, many = beside(rec, partner["now"])
        bad += d
        n.update({"三样": 1, "三样 次": many})
    if not mine:                                                    # 对准：第几次采样用的随机流、在第几个任务步，和同编号的现在相同
        a, b = bt.noise_of(rec), bt.noise_of(partner["now"])
        both = min(len(a), len(b))
        bad += [] if both and a[:both] == b[:both] else [("随机流", "同一次采样的摘要、任务步号")]
        n["随机流"] += 1
    seen = Counter()
    plain = dict(rec, meta=dict(m, way=NOW)) if mine else rec       # 边走边对从头到尾不停，照"现在"推该停在哪：一步都没有
    held = np.zeros(T, int) if mine else st.walk(rec)["held"]
    bad += [("停" if rule in ("停在哪几步", "挪手的账") else rule, what) for rule, what in bt.alone(plain, plain, seen)] + [("停", "有的步是停着的")] * bool(mine and (rec["held"] != 0).any())
    n.update({"没停" if mine else "对准": 1, "挪手": seen["挪手"]})
    bad += [("非有限数", v) for v in bt.finite(rec, held)]
    n["坏数"] += 1
    return {"n": n, "bad": bad, "x": y}


def nowhere(rec, x, other, table):
    """摆不成的：只有说明；10 个方向都试过；同编号同场景的另一支也摆不成，说明一样。"""
    bad = [("摆场景", v) for v in st.lost_check(rec["meta"]["placed"], table, x["instr"], x["layout"], x["episode"])] + [("摆场景", "摆不成，却有轨迹")] * (set(rec) != {"meta"})
    return bad + [("起点", "另一支摆得成，或者试的经过不一样")] * bool(not other["meta"].get("nowhere") or other["meta"]["placed"] != rec["meta"]["placed"])


def matched(rec, layout, way, k, e):
    """旧记录是不是该配的那一局 → 不对的。"""
    m = rec["meta"]
    want = {"layout": layout, "way": way, "instr": k, "episode": e, "seed": ad.SEED + ad.STEP * k + e, "start": e % ad.STARTS, "file": one("", layout, way, k, e)["file"], "batch": "here" if layout == HERE else "moved", "git_dirty": False}
    return [f"{y} 不对" for y, v in want.items() if m.get(y) != v] + ["不是 J 那个提交上跑的"] * (not str(m.get("git_commit", "")).startswith(J_COMMIT))


# ======================================================================
# 一支一份
# ======================================================================
def lean(q0, Q):
    """起始时朝上的那条轴，每一帧和竖直差多少度 [T + 1]（xyzw）。"""
    third = lambda q: np.stack([2 * (q[..., 0] * q[..., 2] - q[..., 1] * q[..., 3]), 2 * (q[..., 1] * q[..., 2] + q[..., 0] * q[..., 3]), 1 - 2 * (q[..., 0] ** 2 + q[..., 1] ** 2)], -1)
    return np.degrees(np.arccos(np.clip(third(Q) @ third(q0), -1, 1)))      # 转动矩阵的第三行：世界竖直方向在物体里怎么指


def knocked(rec):
    """要抓的、目的地以外的东西，有没有被碰倒 → (末帧, 途中任何一帧)。"""
    m, j, O, Q = rec["meta"], ad.JOBS[rec["meta"]["instr"]], rec["state_obj_pos"], rec["state_obj_quat"]
    over = np.zeros(len(O), bool)
    for i, o in enumerate(m["state_objects"]):
        if o not in (j.thing, j.goal):
            over |= (1000 * np.linalg.norm(O[:, i] - O[0, i], axis=1) >= ad.BUMP_MM) | (lean(Q[0, i], Q[:, i]) >= ad.BUMP_DEG)
    return bool(over[-1]), bool(over.any())


def sort_of(body, k):
    """刚体名 → 柜子、酒架、炉子、别的东西、目的地、桌子；别的是 None。"""
    j = ad.JOBS[k]
    kind = next((w for w, head in FIXED.items() if body.startswith(head)), None)
    if kind or body == "table":
        return kind or TABLE_
    o = body.removesuffix("_main")
    return None if o not in st.SHORTER or o == j.thing else TARGET if o == j.goal else OTHER


def arm_hits(rec, a, b):
    """第 a ～ b − 1 行（从 0 数），手臂和爪子碰着的几样。"""
    k, B, C, S = rec["meta"]["instr"], rec["cap_bodies"].tolist(), rec["cap_contact_body"], rec["cap_contact_step"]
    robot, out = [x.startswith(st.ROBOT) for x in B], set()
    for i, j in {tuple(v) for v in C[(S >= a) & (S < b)].tolist()}:
        if robot[i] != robot[j]:
            out.add(sort_of(B[j] if robot[i] else B[i], k))
    return sorted(out & set(BY_ARM), key=BY_ARM.index)


def held_hits(rec, a, b):
    """第 a ～ b − 1 行，手里的东西碰着的几样：接触记录里东西碰东西只有碗那一边的，所以 #1、#9 什么都有，#2、#7 只有碰没碰碗。"""
    k, names, on = rec["meta"]["instr"], rec["contact_bodies"].tolist(), rec["contact_mask"][a:b].any(0)
    thing = ad.JOBS[k].thing
    if thing != st.BOWL:                                            # 碗是另一边：看手里那样有没有碰着它
        return [w for w in BY_HELD[k] if f"{thing}_main" in names and on[names.index(f"{thing}_main")]]
    out = {sort_of(x, k) for x, y in zip(names, on) if y and not x.startswith(st.ROBOT)}
    return sorted(out & set(BY_HELD[k]), key=BY_HELD[k].index)


def arm(rec, f, x=None):
    """一支。f：J 的 align_stats.facts；x：边走边对重算的那份账。"""
    T, own = len(rec["action_cmd"]), np.flatnonzero(rec["own"] == 1)
    close, lift, leave, P, X = f["close"], f["lift"], f["leave"], rec["state_eef_pos"][:, :2], st.spot(rec, THING)
    end, ever = knocked(rec)
    span = None if lift is None else (lift, T if leave is None else leave - 1)
    out = {"success": f["success"], "at": int(own[0]) + 1 if len(own) else None, "close": close, "lift": lift, "leave": leave, "five": FIVE[1 if close is None else 2 if lift is None else 3 if leave is None else 4], "kind": f["kind"], "fell": f["fell"],
           "reach": None if close is None else 1000 * float(np.hypot(*(P[close - 1] - X[close - 1]))), "gap": f["gap"], "bump": end, "ever": ever, "pushed": f["pushed"], "one": arm_hits(rec, 0, T if close is None else close - 1), "two": span and arm_hits(rec, *span), "held": span and held_hits(rec, *span), "empty": bool(span and span[0] >= span[1]), "narrow": narrow(rec)}
    if x is None:
        return out
    D1, D2, L, B, S, far = x["D1"], x["D2"][-1], x["changed"], x["B"], x["S"], lambda v, to: np.hypot(to[0] - v[..., 0], to[1] - v[..., 1])
    first = lambda ok, add: int(np.flatnonzero(ok)[0]) + add if ok.any() else None
    end = T if L is None else L                                     # 第一次：到换的那一步为止（含）
    before = lambda s, to: 1000 * float(far(S[s - 2] if s > 1 else np.zeros(2), to))      # 第 s 步那条命令执行以前还差多少
    return out | {"changed": L, "over": x["over_at"], "B1": first(far(B[:end], D1) <= LITTLE, 1), "S1": 0 if np.hypot(*D1) < CLOSE_ENOUGH else first(far(S[:end], D1) < CLOSE_ENOUGH, 1), "B2": None if L is None else first(far(B[L - 1:], D2) <= LITTLE, 0), "S2": None if L is None else first(far(S[L - 1:], D2) < CLOSE_ENOUGH, 0),
                  "short close": None if close is None else before(close, D1), "short open": None if x["over_at"] is None else before(x["over_at"], D2), "adding": int(x["adding"].sum()), "full": int(x["full"].sum()), "cut": int(x["cut"].sum())}


WALK_ONLY = ("changed", "over", "B1", "S1", "B2", "S2", "short close", "short open", "adding", "full", "cut")
ARM_KEYS = ("success", "at", "close", "lift", "leave", "five", "kind", "fell", "reach", "gap", "bump", "ever", "pushed", "one", "two", "held", "empty", "narrow")
ARM_SAY = dict(zip((*ARM_KEYS, *WALK_ONLY), ("做没做成", "第一次成立在第几步", "合爪", "拿起来", "张爪", "五类里的哪一类", "没做成的是哪样", "掉过没有", "合爪时手离东西", "放手时东西离目的地", "碰倒别的，末帧", "碰倒别的，途中", "目的地被推多远", "第一段碰着什么", "第二段碰着什么", "手里的碰着什么", "第二段是不是空的", "开度不够",
                                             "第几步换", "第几步起不加", "B 第一次到", "S 第一次到", "B 第二次到", "S 第二次到", "合爪以前还差多少", "张爪以前还差多少", "在加的步", "用满的步", "截掉的步")))


def row(k, e, R, X):
    """一个编号一行。R：{(场景, 做法): 记录}；X：{场景: 边走边对重算的账}。G 跟着走：挪了的和同一种做法的原位配，照 J 的登记 l，是一个数，或者一句原因。"""
    F = {z: None if r["meta"].get("nowhere") else st.facts(r) for z, r in R.items()}
    arms = {f"{a}_{w}": F[a, w] and arm(r, F[a, w], X.get(a) if w == WALK else None) for (a, w), r in R.items()}
    ok = lambda a, w: F.get((a, w)) is not None
    G = {f"{a}_{w}": st.pair_of(R[a, w], R[HERE, w], F[a, w], F[HERE, w], a, ALIGN)["close" if a == THING else "hand"] for a in (THING, GOAL) for w in (WALK, ALIGN) if ok(a, w) and ok(HERE, w)}
    off = {a: (1000 * np.array(R[a, WALK]["meta"]["placed"]["offset"])).tolist() for a in (THING, GOAL) if ok(a, WALK)}
    return {"instr": k, "episode": e, "start": e % ad.STARTS, "arms": arms, "G": G, "offset": off}


def steps_of(rows):
    """逐局的每一项，另写的脚本要一个一个对上 → ({支: […]}, {对: G})。"""
    return {f"{w} #{r['instr']} {r['episode']}": None if x is None else [x[c] for c in ARM_KEYS] + [x.get(c) for c in WALK_ONLY] for r in rows for w, x in r["arms"].items()}, {f"{w} #{r['instr']} {r['episode']}": v for r in rows for w, v in r["G"].items()}


def familiar(rows):
    """拿 J 的旧记录对自己的数法：碰倒别的、酒瓶、第二段是空的、五类、#7 碰着碗、开度不够 → 同 KNOWN 的样子。"""
    old = lambda r, a: a == HERE or r["episode"] < HALF
    A = {cell_of(a, k): [r["arms"][f"{a}_{ALIGN}"] for r in rows if r["instr"] == k and old(r, a)] for a, k in CELLS}
    A = {c: [x for x in v if x] for c, v in A.items()}
    every, N = [x for v in A.values() for x in v], [(r["instr"], r["episode"], r["arms"][f"{HERE}_{NOW}"]) for r in rows]
    bottle, seven = A[cell_of(THING, 2)], [x for k, _, x in N if k == 7 and x and x["lift"] is not None]
    met = lambda x: {"柜子", "酒架"} & set(x["one"])
    return {"碰倒": {c: (sum(x["bump"] for x in v), sum(x["ever"] for x in v)) for c, v in A.items()}, "碰倒合起来": (sum(x["bump"] for x in every), sum(x["ever"] for x in every), sum(x["ever"] and not x["bump"] for x in every)), "酒瓶": (len(bottle), sum(bool(met(x)) for x in bottle), sum(bool(met(x)) and not x["success"] for x in bottle)), "第二段是空的": sum(x["empty"] for x in every),
            "原位·现在五类": tuple(sum((FIVE[0] if x is None else x["five"]) == w for *_, x in N) for w in FIVE), "#7 第二段碰着碗": (len(seven), sum(bool(x["held"]) for x in seven)), "开度不够": tuple(sorted((k, e) for k, e, x in N if x and x["narrow"]))}


def narrow(rec):
    """J 的 lift 和多一条开度的“拿起来”不在同一步，或者只有一样有（登记 w）。"""
    c, up, q = rec["action_cmd"][:, 6] > 0, st.rise(rec)[1:] > ad.LIFT, rec["state_gripper_qpos"][1:]
    return st.first_if(c & up) != st.first_if(c & up & (q[:, 0] - q[:, 1] >= ad.GRIP_MIN))


# ======================================================================
# 区间
# ======================================================================
def picks():
    return np.random.default_rng(SEED_DRAW).integers(0, ad.STARTS, (DRAWS, len(INSTR), ad.STARTS))


def at_share(v, p):
    """排好序的 v，第 p × (个数 − 1) 个（从 0 数），线性插值，精确分数。"""
    spot = p * (len(v) - 1)
    i, part = int(spot), spot - int(spot)
    return v[i] if part == 0 else v[i] + part * (v[i + 1] - v[i])


ENDS = Fraction(1, 40), Fraction(39, 40)


def spread(cells, pick):
    """cells：[(哪条指令, [(起点, 整数的差)])]，格与格等权 → {diff, lo, hi：精确分数，百分点；empty：有的格一对都没抽到的几次}。有的格一对都没有 → None。"""
    if any(not g for _, g in cells):
        return None
    draws, empty = None, np.zeros(len(pick), bool)
    for k, g in cells:
        s, d = np.array([v for v, _ in g]), np.array([v for _, v in g], np.int64)
        by, many = np.zeros(ad.STARTS, np.int64), np.zeros(ad.STARTS, np.int64)
        np.add.at(by, s, d)
        np.add.at(many, s, 1)
        p = pick[:, INSTR.index(k)]
        up, down = by[p].sum(1).tolist(), many[p].sum(1).tolist()
        empty |= np.array(down) == 0
        mine = [Fraction(a, b or 1) for a, b in zip(up, down)]
        draws = mine if draws is None else [a + b for a, b in zip(draws, mine)]
    size = Fraction(100, len(cells))
    diff = sum(Fraction(sum(v for _, v in g), len(g)) for _, g in cells) * size
    if empty.any():
        return {"diff": diff, "lo": None, "hi": None, "empty": int(empty.sum())}
    draws.sort()
    return {"diff": diff, "lo": at_share(draws, ENDS[0]) * size, "hi": at_share(draws, ENDS[1]) * size, "empty": 0}


def flip(g):
    """按起点整簇翻符号：每个起点的差之和各自、等概率翻正负，总和的绝对值不小于实际的占几成，整数卷积精确算。g：[(起点, 差)]。"""
    by = Counter()
    for s, d in g:
        by[s] += d
    ways = {0: 1}
    for d in by.values():
        if d:
            more = Counter()
            for v, c in ways.items():
                more[v + d] += c
                more[v - d] += c
            ways = more
    real = abs(sum(by.values()))
    return Fraction(sum(c for v, c in ways.items() if abs(v) >= real), sum(ways.values()))


def mean_ci(items, k, pick):
    """按对平均的区间（G 用）：起点整簇，每次重抽分母重新数。items：[(起点, 数)] → {n, starts, mean, ci, empty}。"""
    out = {"n": len(items), "starts": len({s for s, _ in items}), "mean": None, "ci": None, "empty": 0}
    if not items:
        return out
    s, v = np.array([x for x, _ in items]), np.array([x for _, x in items], float)
    tot, many, p = np.bincount(s, v, ad.STARTS), np.bincount(s, None, ad.STARTS), pick[:, INSTR.index(k)]
    down = many[p].sum(1)
    out |= {"mean": float(v.mean()), "empty": int((down == 0).sum())}
    return out if out["empty"] else dict(out, ci=np.quantile(tot[p].sum(1) / down, [0.025, 0.975]).tolist())


# ======================================================================
# 报表里的数
# ======================================================================
half = lambda v: float(np.median(v)) if len(v) else None
nine = lambda v: float(np.quantile(v, 0.9)) if len(v) else None
have = lambda v: [x for x in v if x is not None]


def pairs(rows, k, a, b, key="success", most=None, least=0):
    """这条指令里两支都摆得成的配对 → [(起点, 前者, 后者)]。a、b：场景_做法。"""
    return [(r["start"], int(r["arms"][a][key]), int(r["arms"][b][key])) for r in rows if r["instr"] == k and least <= r["episode"] < (most or 10 ** 9) and r["arms"].get(a) and r["arms"].get(b)]


def contrast(rows, cells, pick, key="success", most=None):
    """cells：[(名字, 指令, 前者, 后者)]，等权 → {n, a, b, lost, won, diff, lo, hi, empty, each: {名字: …加 p、flip}}。"""
    G = {c: (k, pairs(rows, k, a, b, key, most)) for c, k, a, b in cells}
    count = lambda g: {"n": len(g), "a": sum(x for _, x, _ in g), "b": sum(y for *_, y in g), "lost": sum(x < y for _, x, y in g), "won": sum(x > y for _, x, y in g)}
    d = lambda g: [(s, x - y) for s, x, y in g]
    blank = {"diff": None, "lo": None, "hi": None, "empty": 0}
    each = {c: count(g) | (spread([(k, d(g))], pick) or blank) | {"p": mcnemar_exact(count(g)["won"], count(g)["lost"]), "flip": flip(d(g))} for c, (k, g) in G.items()}
    return {**{x: sum(v[x] for v in each.values()) for x in ("n", "a", "b", "lost", "won")}, **(spread([(k, d(g)) for k, g in G.values()], pick) or blank), "each": each}


def cells_of(places, one_, two, here=None):
    """[(格, 指令, 前者, 后者)]。here：后者另取哪个场景的。"""
    return [(cell_of(a, k), k, f"{a}_{one_}", f"{here or a}_{two}") for a, k in CELLS if a in places]


def tests(rows, pick):
    every = (HERE, THING, GOAL)
    C = {"一": contrast(rows, cells_of((THING,), WALK, ALIGN), pick), "二": contrast(rows, cells_of((GOAL,), WALK, ALIGN), pick), "三": contrast(rows, cells_of((HERE,), WALK, NOW), pick), "四": contrast(rows, cells_of(every, WALK, ALIGN), pick, "bump"),
         "原位对对准": contrast(rows, cells_of((HERE,), WALK, ALIGN), pick), "原位对只停": contrast(rows, cells_of((HERE,), WALK, STOP), pick, most=HALF), "挪抓对现在": contrast(rows, cells_of((THING,), WALK, NOW), pick, most=HALF), "挪放对现在": contrast(rows, cells_of((GOAL,), WALK, NOW), pick, most=HALF),
         "J 1a": contrast(rows, cells_of((THING,), WALK, NOW, HERE), pick, most=HALF), "J 2a": contrast(rows, cells_of((GOAL,), WALK, NOW, HERE), pick, most=HALF)}
    ok = {i: passes(C[i], i) for i in LINE}
    return C, ok


def passes(c, i):
    """正好碰线算没过；没有区间也算没过。"""
    end = c["hi" if i == "四" else "lo"]
    return bool(end is not None and (end < LINE[i] if i == "四" else end > LINE[i]))


J_LINES = {"1a": ("J 1a", -10), "1b": ("挪抓对现在", 0), "2a": ("J 2a", -10), "2b": ("挪放对现在", 0), "3": ("三", -5)}      # 照 J 的三条线：拿哪个差，下界要高于几


def won_table(rows):
    """九格三支各做成多少，对准的前后两半；用了几步。"""
    out = {}
    for a, k in CELLS:
        mine = [r for r in rows if r["instr"] == k]
        get = lambda w, few=0, many=10 ** 9, a=a, mine=mine: [r["arms"].get(f"{a}_{w}") for r in mine if few <= r["episode"] < many and f"{a}_{w}" in r["arms"]]
        c = {"asked": len(get(WALK)), "lost": sum(x is None for x in get(WALK))}
        for w in (WALK, ALIGN, NOW, STOP):
            g = get(w)
            if g:
                c[w] = {"n": len(have(g)), "won": sum(x["success"] for x in have(g)), "steps": half(have([x["at"] for x in have(g)]))}
        if a != HERE:
            c |= {f"对准 {w}": {"n": len(have(g)), "won": sum(x["success"] for x in have(g))} for w, g in (("前半", get(ALIGN, 0, HALF)), ("后半", get(ALIGN, HALF)))}
        for w in (ALIGN, NOW):
            d = [r["arms"][f"{a}_{WALK}"]["at"] - r["arms"][f"{a}_{w}"]["at"] for r in mine if r["arms"].get(f"{a}_{WALK}") and r["arms"].get(f"{a}_{w}") and r["arms"][f"{a}_{WALK}"]["success"] and r["arms"][f"{a}_{w}"]["success"]]
            c[f"步 减{SAY[w]}"] = {"n": len(d), "mid": half(d)}
        out[cell_of(a, k)] = c
    return out


def ledger_table(rows):
    """账到了没有：每一格。"""
    out = {}
    for a, k in CELLS:
        g = have([r["arms"][f"{a}_{WALK}"] for r in rows if r["instr"] == k])
        yes = [x for x in g if x["changed"] is not None]
        col = lambda c, g=g: have([x[c] for x in g])
        add = sum(x["adding"] for x in g)
        out[cell_of(a, k)] = {"n": len(g), "changed": len(yes), "over": len(col("over")), "over at": half(col("over")), "over not leave": sum(x["over"] is not None and x["over"] != x["leave"] for x in yes),
                              **{f"{c} mid": half(col(c)) for c in ("B1", "S1", "B2", "S2")}, "B1 missed": sum(x["B1"] is None for x in g), "S1 missed": sum(x["S1"] is None for x in g), "B2 missed": sum(x["B2"] is None for x in yes), "S2 missed": sum(x["S2"] is None for x in yes),
                              **{f"{c} {w}": f(col(c)) for c in ("short close", "short open") for w, f in (("mid", half), ("nine", nine))}, "short open far": sum(v > FAR for v in col("short open")), "adding": add, "full": sum(x["full"] for x in g), "cut": sum(x["cut"] for x in g),
                              "both": sum(x["changed"] is not None and x["lift"] is not None for x in g), "same step": sum(x["changed"] is not None and x["changed"] == x["lift"] for x in g), "only J": sum(x["changed"] is None and x["lift"] is not None for x in g), "only mine": sum(x["changed"] is not None and x["lift"] is None for x in g)}
    return out


def follow_table(rows, pick):
    """G、合爪时手离东西、放手时东西离目的地；没做成的四样、掉过、五类、碰倒、目的地被推。"""
    out = {}
    for a, k in CELLS:
        for w in (WALK, ALIGN):
            arms = [r["arms"][f"{a}_{w}"] for r in rows if r["instr"] == k]
            g, c = have(arms), {}
            if a != HERE:
                P = [(r["start"], r["G"][f"{a}_{w}"]) for r in rows if r["instr"] == k and f"{a}_{w}" in r["G"]]
                c["G"] = mean_ci([(s, v) for s, v in P if not isinstance(v, str)], k, pick) | {"out": dict(sorted(Counter(v for _, v in P if isinstance(v, str)).items()))}
            for x in ("reach", "gap"):
                v = have([y[x] for y in g])
                c[x] = {"n": len(v), "mid": half(v), "nine": nine(v)}
            c |= {f"kind {x}": sum(y["kind"] == x for y in g) for x in st.KINDS} | {"fell": sum(y["fell"] for y in g), "bump": sum(y["bump"] for y in g), "ever": sum(y["ever"] for y in g), "back": sum(y["ever"] and not y["bump"] for y in g)}
            c |= {f"five {x}": sum((FIVE[0] if y is None else y["five"]) == x for y in arms) for x in FIVE}
            v = have([y["pushed"] for y in g])
            c["pushed"] = {"n": len(v), "mid": half(v), "far": sum(x >= ad.BUMP_MM for x in v)}
            out[f"{cell_of(a, k)} {w}"] = c
    return out


def road(rows):
    """路上碰着什么，和对准配对：{格: {第一段 / 第二段 / 手里的: {n, 缺, 各样: {两支都有, 多出来的, 没有了的}}}}。"""
    out = {}
    for a, k in CELLS:
        P = [(r["arms"][f"{a}_{WALK}"], r["arms"][f"{a}_{ALIGN}"]) for r in rows if r["instr"] == k and r["arms"].get(f"{a}_{WALK}") and r["arms"].get(f"{a}_{ALIGN}")]
        up = [(x, y) for x, y in P if x["lift"] is not None and y["lift"] is not None]
        lack = {"只有边走边对拿起来过": sum(x["lift"] is not None and y["lift"] is None for x, y in P), "只有对准拿起来过": sum(x["lift"] is None and y["lift"] is not None for x, y in P), "都没拿起来过": sum(x["lift"] is None and y["lift"] is None for x, y in P)}
        tally = lambda g, key, kinds: {w: {"both": sum(w in x[key] and w in y[key] for x, y in g), "more": sum(w in x[key] and w not in y[key] for x, y in g), "less": sum(w not in x[key] and w in y[key] for x, y in g)} for w in kinds}
        out[cell_of(a, k)] = {"第一段": {"n": len(P), **tally(P, "one", BY_ARM)}, "第二段": {"n": len(up), "空的": [sum(x["empty"] for x, _ in up), sum(y["empty"] for _, y in up)], **lack, **tally(up, "two", BY_ARM)}, "手里的": {"n": len(up), **tally(up, "held", BY_HELD[k])}}
    return out


def bottle(rows):
    """酒瓶挪抓：往 −y 挪 15 毫米以上的和其余的，两支各做成多少，第一段先碰过柜子或酒架的、其中没做成的。"""
    P = [(r["offset"][THING][1], r["arms"][f"{THING}_{WALK}"], r["arms"][f"{THING}_{ALIGN}"]) for r in rows if r["instr"] == 2 and r["arms"].get(f"{THING}_{WALK}") and r["arms"].get(f"{THING}_{ALIGN}")]
    met, out = lambda x: bool({"柜子", "酒架"} & set(x["one"])), {}
    for w, g in (("往 −y 15 毫米以上", [p for p in P if p[0] <= SIDE]), ("其余的", [p for p in P if p[0] > SIDE]), ("合起来", P)):
        out[w] = {"n": len(g)} | {f"{SAY[z]} {c}": sum(f(p[i]) for p in g) for i, z in ((1, WALK), (2, ALIGN)) for c, f in (("做成", lambda x: x["success"]), ("先碰过", met), ("碰过没做成", lambda x: met(x) and not x["success"]))} | {"多出来的": sum(met(p[1]) and not met(p[2]) for p in g), "没有了的": sum(met(p[2]) and not met(p[1]) for p in g)}
    return out


def report(rows):
    pick = picks()
    C, ok = tests(rows, pick)
    return {"tests": C, "ok": ok, "passed": all(ok.values()), "J": {i: bool(C[c]["lo"] is not None and C[c]["lo"] > v) for i, (c, v) in J_LINES.items()}, "won": won_table(rows), "ledger": ledger_table(rows), "follow": follow_table(rows, pick), "road": road(rows), "bottle": bottle(rows)}


# ======================================================================
# 预测、读法、摊平
# ======================================================================
CANNOT = "不可判"
within = lambda v, a, b: Fraction(a) <= Fraction(v) <= Fraction(b)


def share_far(R):
    """第 5 条的口径：挪了的五格里，换过、后来又张过爪的合起来，张爪以前还差 5 毫米以上的 → (几局, 分母)。"""
    L = [R["ledger"][cell_of(a, k)] for a, k in CELLS if a != HERE]
    return sum(x["short open far"] for x in L), sum(x["over"] for x in L)


def g_mean(R, a):
    """几格的 G 等权平均；有一格算不了就算不了。"""
    v = [R["follow"][f"{cell_of(b, k)} {WALK}"]["G"]["mean"] for b, k in CELLS if b == a]
    return None if None in v else sum(map(Fraction, v)) / len(v)


def predictions(R):
    """按点估计、不舍入判，区间含两端；几件事连着写的都对才算成立。"""
    d, ok, (far, all_) = {i: R["tests"][i]["diff"] for i in LINE}, R["ok"], share_far(R)
    share, grab, put = Fraction(100 * far, all_) if all_ else None, g_mean(R, THING), g_mean(R, GOAL)
    wine = R["tests"]["一"]["each"][cell_of(THING, 2)]["diff"]
    say = lambda *v: CANNOT if any(x is None for x, *_ in v) else "成立" if all(within(*x) if len(x) == 3 else x[0] for x in v) else "不成立"
    num = lambda v, f="+.2f": "—" if v is None else format(float(v), f)
    gate = lambda i: f"第{i}条{'过' if ok[i] else '没过'}"
    five, gs = f"{far}/{all_} = {num(share, '.1f')}%", f"{num(grab, '.3f')}，{num(put, '.3f')}"
    return [["Claude 1", "第一条过，差在 −2.5～+2.5", f"{num(d['一'])}，{gate('一')}", say((ok["一"],), (d["一"], "-5/2", "5/2"))], ["Claude 2", "第二条过，差在 −3～+3", f"{num(d['二'])}，{gate('二')}", say((ok["二"],), (d["二"], -3, 3))], ["Claude 3", "第三条过，差在 +0.5～+4.5", f"{num(d['三'])}，{gate('三')}", say((ok["三"],), (d["三"], "1/2", "9/2"))],
            ["Claude 4", "第四条过，差在 −1.0～+1.5", f"{num(d['四'])}，{gate('四')}", say((ok["四"],), (d["四"], -1, "3/2"))], ["Claude 5", "张爪以前还差 5 毫米以上的不超过 5%", five, say((share, 0, 5))], ["Claude 6", "挪抓三条平均 G 0.95～1.08，挪放两条平均 0.88～1.02", gs, say((grab, "19/20", "27/25"), (put, "22/25", "51/50"))], ["Claude 7", "酒瓶挪抓，边走边对 − 对准在 −6～+6", num(wine), say((wine, -6, 6))],
            ["Astra 1", "第一条没过，差 −5.5～+1.5", f"{num(d['一'])}，{gate('一')}", say((not ok["一"],), (d["一"], "-11/2", "3/2"))], ["Astra 2", "第二条没过，差 −6～+2", f"{num(d['二'])}，{gate('二')}", say((not ok["二"],), (d["二"], -6, 2))], ["Astra 3", "第三条过，差 −2～+3", f"{num(d['三'])}，{gate('三')}", say((ok["三"],), (d["三"], -2, 3))],
            ["Astra 4", "第四条过，差 −0.5～+2.5", f"{num(d['四'])}，{gate('四')}", say((ok["四"],), (d["四"], "-1/2", "5/2"))], ["Astra 5", "张爪以前还差 5 毫米以上的不超过 8%", five, say((share, 0, 8))], ["Astra 6", "挪抓三条平均 G 0.88～1.08，挪放两条平均 0.76～1.04", gs, say((grab, "22/25", "27/25"), (put, "19/25", "26/25"))], ["Astra 7", "酒瓶挪抓差 −12～+4", num(wine), say((wine, -12, 4))]]


def reading(R):
    """第 7 节，事先说好怎么读 → [[看到什么, 怎么读]]。四条分开说。"""
    ok, out = R["ok"], []
    if all(ok.values()):
        out.append(["四条都过", "只列作候选，**不直接替代 J**。先看每条指令有没有退步，路上碰着的是不是多了，再商量下一步做什么。写不写开关、装不装，另行批准"])
    for i, w in (("一", "挪抓"), ("二", "挪放")):
        if not ok[i]:
            out.append([f"第{i}条没过", f"没证明保得住，是{w}；对准还是停两次的做法。没加完的、跟得不准的、碰着的各几局，见下面几张表。不加回合，不改线"])
    if not ok["三"]:
        out.append(["第三条没过", "没证明不带坏，不用"])
    if not ok["四"]:
        out.append(["第四条没过", "没证明不多碰倒，不用，先想路"])
    return out


def tame(x):
    """可以写进 JSON 的样子：分数写成 [分子, 分母]；有非有限数就报错。"""
    if isinstance(x, dict):
        return {str(k): tame(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tame(v) for v in x]
    if isinstance(x, Fraction):
        return [x.numerator, x.denominator]
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(x):
            raise ValueError("报表里出了非有限数")
        return float(x)
    return x.item() if isinstance(x, np.generic) else x


def numbers(R):
    """报表里的数，摊平成 {名字: 数}：另写的脚本从原始记录重算，要全都对得上。"""
    out = {}

    def put(head, v):
        for k, x in v.items():
            put(f"{head} {k}", x) if isinstance(x, dict) else out.__setitem__(f"{head} {k}", x)
    put("N", R)
    return tame(out | {f"预测 {w}": v for w, _, _, v in predictions(R)})


# ======================================================================
# 报表
# ======================================================================
def lines(R):
    C, W, L, F, out = R["tests"], R["won"], R["ledger"], R["follow"], []
    pc = lambda v, f="+.1f": "—" if v is None else format(float(v), f)
    span = lambda c: f"没有区间：{c['empty']} 次重抽有的格一对都没抽到" if c["empty"] else f"{pc(c['lo'])}～{pc(c['hi'])}"
    mm, tick = lambda v, f=".1f": "—" if v is None else format(v, f), lambda b: "过" if b else "**没过**"
    share, small = lambda a, b: f"{100 * a / b:.0f}%" if b else "—", lambda p: format(float(p), ".4f")
    say = {"一": "挪了要抓的：边走边对 − 对准，#1、#2、#7 等权", "二": "挪了目的地：边走边对 − 对准，#7、#9 等权", "三": "什么都没挪：边走边对 − 现在，四条等权", "四": "碰倒别的：边走边对 − 对准，九格等权"}
    line = lambda c: [c["n"], f"{c['a']} / {c['b']}", pc(c["diff"]), span(c), c["lost"], c["won"]]
    head = ["几对", "前者 / 后者", "差（百分点）", "95% 区间", "后者有、前者没有", "前者有、后者没有"]
    out += ["## 四条", "", "都过才算过。过没过拿精确分数判，正好碰线算没过。这是**平均的筛选线**：过了不等于每条指令都不劣。第四条只看末帧，管不住路上，过了不说安全。过了也只列作候选。", "",
            *hs.table(["", *head, "过线", "判的那一端", ""], [[f"**{i}、{say[i]}**", *line(C[i]), f"{'上界低于' if i == '四' else '下界高于'} {LINE[i]:+d}", pc(C[i]["hi" if i == "四" else "lo"], "+.3f"), tick(R["ok"][i])] for i in LINE])]
    each = lambda i: [[name(*c), *line(C[i]["each"][cell_of(*c)]), small(C[i]["each"][cell_of(*c)]["p"]), small(C[i]["each"][cell_of(*c)]["flip"])] for c in CELLS if cell_of(*c) in C[i]["each"]]
    out += ["## 照第 7 节怎么读", "", *hs.table(["看到什么", "怎么读"], reading(R)), "## 做成：九格三支", "", "“现在”挪了的只有前一半编号。对准挪了的，前一半是 J 的旧记录，后一半是这次新补的。", "",
            *hs.table(["", "清单几个", "摆不成", *(SAY[w] for w in (WALK, ALIGN, NOW, STOP)), "对准前一半", "对准后一半"], [[name(*c), W[cell_of(*c)]["asked"], W[cell_of(*c)]["lost"], *(f"{W[cell_of(*c)][w]['won']}/{W[cell_of(*c)][w]['n']}" if w in W[cell_of(*c)] else "—" for w in (WALK, ALIGN, NOW, STOP, "对准 前半", "对准 后半"))] for c in CELLS])]
    every = {"一": "挪了要抓的，对对准", "二": "挪了目的地，对对准", "三": "原位，对现在", "原位对对准": "原位，对对准", "原位对只停": f"原位，对只停（前 {HALF} 个）", "挪抓对现在": f"挪了要抓的，对现在（前 {HALF} 个）", "挪放对现在": f"挪了目的地，对现在（前 {HALF} 个）"}
    out += ["## 做成：每一格自己的差", "", "只描述，没有校正，不当判据。McNemar 是精确检验；翻符号按起点整簇，精确算。", ""]
    out += hs.table(["", *head, "McNemar", "翻符号"], [r for i, w in every.items() for r in ([[f"**{w}，等权**", *line(C[i]), "", ""]] + each(i))])
    jay = {"1a": f"挪抓：边走边对 − 原位·现在（前 {HALF} 个）", "1b": "挪抓：边走边对 − 同布局的现在", "2a": f"挪放：边走边对 − 原位·现在（前 {HALF} 个）", "2b": "挪放：边走边对 − 同布局的现在", "3": "原位：边走边对 − 现在"}
    out += ["## 照 J 的三条线（只作对照）", "", *hs.table(["", *head, "J 的线", ""], [[f"{i} {jay[i]}", *line(C[c]), f"下界高于 {v:+d}", tick(R["J"][i])] for i, (c, v) in J_LINES.items()])]
    out += ["## 用了几步", "", "第一次成立在第几个实际执行的步，停的也算，做成的那些的中位；右边两列是两边都做成的，逐对的差。", "", *hs.table(["", SAY[WALK], SAY[ALIGN], SAY[NOW], "边走边对 − 对准（几对）", "边走边对 − 现在（几对）"], [[name(*c), *(mm(x.get(w, {}).get("steps"), ".0f") for w in (WALK, ALIGN, NOW)), *(f"{mm(y['mid'], '+.0f')}（{y['n']}）" for y in (x["步 减对准"], x["步 减现在"]))] for c in CELLS for x in [W[cell_of(*c)]]])]
    out += ["## 加到了没有", "", "B 是已经多发的最后一共会走多少，S 是到现在多走了多少，都是照账算的，不是手真的到了哪里。第几步是中位，括号里是没到的几局：第一次从开局数，到换为止；第二次从换的那一步数。", "",
            *hs.table(["", "几局", "换过", "B 第一次到", "S 第一次到", "B 第二次到", "S 第二次到", "合爪以前还差，毫米：中位 / 九成", "张爪以前还差：中位 / 九成", "其中 > 5 毫米的"], [[name(*c), x["n"], x["changed"], *(f"{mm(x[f'{y} mid'], '.0f')}（{x[f'{y} missed']}）" for y in ("B1", "S1", "B2", "S2")), f"{mm(x['short close mid'])} / {mm(x['short close nine'])}", f"{mm(x['short open mid'])} / {mm(x['short open nine'])}", f"{x['short open far']} / {x['over']}"] for c in CELLS for x in [L[cell_of(*c)]]]),
            *hs.table(["", "没换过", "换过、没张过爪", "永久不加在第几步（中位）", "和 J 的张爪不在同一步", "还有欠、在加的步", "用满每步 0.4 的", "顶满被截掉的", "换和 J 的拿起来同一步", "只有 J 的", "只有换"], [[name(*c), x["n"] - x["changed"], x["changed"] - x["over"], mm(x["over at"], ".0f"), x["over not leave"], f"{x['adding']:,}", share(x["full"], x["adding"]), share(x["cut"], x["adding"]), f"{x['same step']} / {x['both']}", x["only J"], x["only mine"]] for c in CELLS for x in [L[cell_of(*c)]]])]
    G = lambda x: ["—", "—", "—", "—"] if x is None else [mm(x["mean"], "+.3f"), "—" if x["ci"] is None else f"{x['ci'][0]:+.3f}～{x['ci'][1]:+.3f}", x["n"], "，".join(f"{a} {b}" for a, b in x["out"].items()) or "—"]
    two = [(c, w, F[f"{cell_of(*c)} {w}"]) for c in CELLS for w in (WALK, ALIGN)]
    out += ["## 跟着走、合爪时、放手时", "", "G：挪抓看第一次合爪以前的手，挪放看拿起来以后第一次张爪以前的手，1 是完全跟着。距离是水平的，毫米，中位 / 九成。", "", *hs.table(["", "", "G", "95% 区间", "几对", "没进去的", "合爪时手离东西", "放手时东西离目的地"], [[name(*c), SAY[w], *G(x.get("G")), f"{mm(x['reach']['mid'])} / {mm(x['reach']['nine'])}", f"{mm(x['gap']['mid'])} / {mm(x['gap']['nine'])}"] for c, w, x in two])]
    out += ["## 用不上的局、没做成的分四样", "", "五类互相不重，加起来是清单的全部。没做成的照 J 分。", "", *hs.table(["", "", *FIVE, *(f"没做成：{x}" for x in st.KINDS), "掉过东西的（做没做成都算）"], [[name(*c), SAY[w], *(x[f"five {y}"] for y in FIVE), *(x[f"kind {y}"] for y in st.KINDS), x["fell"]] for c, w, x in two])]
    out += ["## 碰倒别的；目的地自己被推多远", "", "挪了 20 毫米以上，或者歪了 30 度以上。途中 = 任何一帧；回来了 = 途中有、末帧没有。", "", *hs.table(["", "", "末帧", "途中", "回来了", "目的地被推，毫米（中位）", "其中 20 毫米以上"], [[name(*c), SAY[w], x["bump"], x["ever"], x["back"], mm(x["pushed"]["mid"]) if x["pushed"]["n"] else "—", x["pushed"]["far"] if x["pushed"]["n"] else "—"] for c, w, x in two]),
            *hs.table(["第四条，每一格", *head, "McNemar", "翻符号"], each("四"))]
    cut = lambda x, w: f"{x[w]['both']}，+{x[w]['more']}，−{x[w]['less']}" if w in x else "没有记"
    road_ = R["road"]
    out += ["## 路上碰着什么，和对准配对", "", "每格三个数：两支都碰过的，边走边对多出来的，没有了的（局）。照实际执行的步数，对准停着的步也在里面。", "", "手臂和爪子，第一段：从起步到第一次要合爪的那一步以前。", "", *hs.table(["", "几对", *BY_ARM], [[name(*c), x["n"], *(cut(x, w) for w in BY_ARM)] for c in CELLS for x in [road_[cell_of(*c)]["第一段"]]]),
            "手臂和爪子，第二段：从拿起来到第一次要张爪的那一步以前，只在两支都拿起来过的编号上配；空的 = 刚拿起来下一步就张了。", "", *hs.table(["", "几对", "空的：边走边对 / 对准", "只有边走边对拿起来过", "只有对准拿起来过", "都没拿起来过", *BY_ARM], [[name(*c), x["n"], f"{x['空的'][0]} / {x['空的'][1]}", x["只有边走边对拿起来过"], x["只有对准拿起来过"], x["都没拿起来过"], *(cut(x, w) for w in BY_ARM)] for c in CELLS for x in [road_[cell_of(*c)]["第二段"]]]),
            "手里的东西，第二段：接触记录里东西碰东西只有碗那一边的，#1、#9 手里就是碗；#2、#7 只查得到碰没碰碗，别的没有记。#1 的目的地在炉子上，归炉子。", "", *hs.table(["", "几对", *(kinds := (*FIXED, OTHER, TARGET, TABLE_))], [[name(*c), x["n"], *("归炉子" if (c[1], w) == (1, TARGET) else cut(x, w) + ("（只有碗）" if w in x and c[1] in (2, 7) else "") for w in kinds)] for c in CELLS for x in [road_[cell_of(*c)]["手里的"]]])]
    B = R["bottle"]
    out += ["## 酒瓶挪抓单列", "", "先碰过 = 第一次合爪以前，手臂或爪子碰过柜子或酒架。不当判据。", "", *hs.table(["", "几对", *(f"{SAY[w]}，{c}" for w in (WALK, ALIGN) for c in ("做成", "先碰过", "碰过没做成")), "先碰过，多出来的", "没有了的"], [[w, x["n"], *(x[f"{SAY[z]} {c}"] for z in (WALK, ALIGN) for c in ("做成", "先碰过", "碰过没做成")), x["多出来的"], x["没有了的"]] for w, x in B.items()])]
    return out + ["## 预测", "", *hs.table(["", "内容", "数", "判定"], predictions(R))]


if __name__ == "__main__":
    from cerebel.evaluation import walk_synth
    walk_synth.main()
