"""半路又挪（P）的核对、数法、五条判据、预测、报表（设计见 docs/gen2/again.md 第 5～8 节和登记）。只用 numpy，离线读逐步记录，不载入中间层；只有 feeds 要用 torch 拼五样，叫到的时候才载入。

和跑批那边分开写的，都不从 again_design、again 取：
registered  该跑哪些：规模、编号、第几步起滑从设计原文读；N 摆不成的从 N 的旧记录里认
replay      从真的状态、策略原来的命令，照登记写死的次序把账、换、门、认、每一帧的减数重算一遍；冻结的那支就是 N 的
slides      该滑哪几步、为什么停，从这一局自己的状态和执行过的命令另推；平移前后的整份仿真状态逐位比
together    和 N 的原位同编号逐位比到第一件会让它们分开的事为止
arm         一支一份；事件、碰倒、接触照 N 的读法（walk_stats），另加还差多少、第几步到、门、滑了几段、连着碰几步、进展小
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
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation.align_design import ALIGN, GOAL, HERE, NOW, THING

DOC = Path(__file__).resolve().parents[3] / "docs/gen2/again.md"
N, J, N_COMMIT, J_COMMIT = "runs/gen2_walk", "runs/gen2_align", "72e64cd", "d2c9e75"      # 旧记录在哪，在哪个提交上跑的
AGAIN, WALK = "again", "walk"
PLAIN, STILL, MAIN, LATE = "plain", "still", "main", "late"
INSTR = wt.INSTR
SCALE = {}                                                          # 缩小的假批次才用：{设计里的个数: 缩小以后的}
FEW = 200                                                           # 两支、三个时刻都有的前几个
BY_HAND, BY_GOAL, MOVED, PARTS, ENOUGH = 0.150, 0.100, 0.001, 10, 1e-12      # 两道门；动了几米才算动；几段；控制器的点差不到几米
RATE, STAY, GONE = 0.27, 0.6, 0.4
ONE, TOP_UP, LITTLE = RATE * 0.05, 0.4, 1e-9
WINDOW, REACH_MM, NEED, SLOWLY, LONG = 10, 12.0, 15.0, 0.2, 20      # 进展小的线：几步的窗，命令 1 一步本该走几毫米，本该走几毫米以上，走了不到几成，连着几个窗
NEAR_MM, FAR_MM, ARRIVED, DRIFT = 5.0, 10.0, 0.001, 0.1             # 还差几毫米以内；S 到了（米）；自己走掉几毫米以上
SEED_DRAW = 20270703
LINE = {"一": 10, "二": 10, "三": -5, "四": -5, "五": 2}             # 五条的线，百分点
SIDE = -15.0
CELLS = ((THING, 1), (THING, 2), (THING, 7), (GOAL, 7), (GOAL, 9))
GRAB, CARRY = CELLS[:3], CELLS[3:]
LEVELS = ("主要的", "晚一点", "更晚")
SAY = {AGAIN: "更新", WALK: "冻结", "start": "一开始就挪好的 N", "here": "N 原位"}
PLACE = {THING: "去抓", GOAL: "拿着走"}
WHY_SHUT = ("合过爪", "近了", "张爪", "一拿起来就近")
WHY_STOP = ("滑满了", "合过爪了", "张过爪了", "一直没拿起来", "回合结束了")
ROBOT_ROOT = "robot0_base"
KNOWN = {"做成": {HERE: (1472, 1600), THING: (973, 1197), GOAL: (696, 800)}, "进展小": (94, 90), "stalled": (72, 71)}      # 先拿 N、J 的旧记录对自己的数法（登记 h、i）
NEW_META, NAMED = ("slide", "after", "slid", "heard"), ("way", "file")      # meta 里新加的；更新和冻结名字不同
NEW_COLUMNS = ("slide_on", "slide_step", "slide_before", "slide_after", "again_point")
FOLLOW_COLUMNS = ("again_open", "again_new", "again_seen", "again_aim", "again_goal", "again_used")
cell_of = lambda a, k: f"{a} #{k}"
name = lambda a, k: f"{PLACE[a]} #{k} {wt.SHORT[k]}"
arm_of = lambda a, t, way: f"{a}{t:02d}_{way}"                       # 逐局那张表里，一支叫什么
start_of = lambda a: f"start_{a}"


# ======================================================================
# 该跑哪些
# ======================================================================
def times(text=None):
    """→ {要抓的 / 目的地: (主要的, 晚一点, 更晚各在第几步以后起滑)}, 五格, {几个编号}。从设计原文第 4 节读。"""
    text = text or DOC.read_text()
    part = text[text.index("## 4. 跑什么"): text.index("## 5. 怎么算")]
    num, small = lambda s: int(s.replace(",", "")), lambda n: SCALE.get(n, n)
    ks = lambda s: tuple(int(x) for x in re.findall(r"#(\d+)", s))
    grab = re.search(r"\| \*\*主要的\*\* \| 去抓，第 (\d+) 步 \| ([#\d、]+) \| 各 (\d+) \| 各 (\d+) \|", part).groups()
    carry = re.search(r"\| \*\*主要的\*\* \| 拿起来就滑 \| ([#\d、]+) \| 各 (\d+) \| 各 (\d+) \|", part).groups()
    late = [re.search(rf"\| {w} \| 第 (\d+) 步；拿起来 (\d+) 步 \| 同上 \| 各 (\d+) \| 各 (\d+) \|", part).groups() for w in LEVELS[1:]]
    still, plain = re.search(r"更新，什么都不滑，原位四条各前 (\d+)；冻结，什么都不滑，各前 (\d+)。", part).groups()
    when = {THING: (num(grab[0]), *(num(x[0]) for x in late)), GOAL: (0, *(num(x[1]) for x in late))}
    cells = tuple((THING, k) for k in ks(grab[1])) + tuple((GOAL, k) for k in ks(carry[0]))
    many = {(THING, 0): (grab[2], grab[3]), (GOAL, 0): (carry[1], carry[2])} | {(a, i + 1): x[2:] for a in (THING, GOAL) for i, x in enumerate(late)}
    return when, cells, {z: tuple(small(num(v)) for v in x) for z, x in many.items()}, small(num(still)), small(num(plain))


def registered(lost, text=None):
    """→ [{path, batch, file, slide, after, way, instr, episode, level}]。lost：N 摆不成的 {(场景, 指令, 编号)}，从 N 的旧记录里认。"""
    when, cells, many, still, plain = times(text)
    out = [one(PLAIN, None, None, WALK, k, e) for k in INSTR for e in range(plain)] + [one(STILL, None, None, AGAIN, k, e) for k in INSTR for e in range(still)]
    for a, k in cells:
        for i, t in enumerate(when[a]):
            for way, n in zip((AGAIN, WALK), many[a, i]):
                out += [one(LATE if i else MAIN, a, t, way, k, e, i) for e in range(n) if (a, k, e) not in lost]
    return out


def one(batch, slide, after, way, k, e, level=None):
    file = f"steps/{ {THING: 'grab', GOAL: 'carry'}[slide]}{after:02d}_{way}_i{k:02d}_ep{e:03d}.npz" if slide else f"steps/here_{way}_i{k:02d}_ep{e:03d}.npz"
    return {"path": f"{batch}/{file}", "batch": batch, "file": file, "slide": slide, "after": after, "way": way, "instr": k, "episode": e, "level": level}


def n_path(layout, k, e):
    """N 的边走边对。"""
    return f"{N}/walk/steps/{layout}_{WALK}_i{k:02d}_ep{e:03d}.npz"


def align_path(layout, k, e):
    """对准：J 有的用 J 的，后一半是 N 那次补的。"""
    home = f"{N}/align" if layout != HERE and e >= wt.HALF else f"{J}/{'here' if layout == HERE else 'moved'}"
    return f"{home}/steps/{layout}_{ALIGN}_i{k:02d}_ep{e:03d}.npz"


def many_ids():
    return SCALE.get(400, 400)


# ======================================================================
# 核对：每条问题 = (哪一条, 说明)，说明里不带数值
# ======================================================================
def points(rec):
    """要抓的、目的地参考点每一行的位置 [T+1, 3]。"""
    m, j = rec["meta"], ad.JOBS[rec["meta"]["instr"]]
    row = lambda o: rec["state_obj_pos"][:, m["state_objects"].index(o)]
    return row(j.thing), rec["state_site_pos"][:, m["state_sites"].index(j.goal)] if j.sites else row(j.goal)


def replay(rec, follow):
    """从真的状态、策略原来的命令重算 → {列: [T, …], D1, D2: [量过、认过的几次], changed, over_at, sent, marks: [每一行的 (S, o)], goals: [每一行自己的目的地减数], shut, news, open, new, seen, aim}。follow：更新的那一支。"""
    raw, hand, q, zero = rec["walk_raw"], rec["state_eef_pos"], rec["state_gripper_qpos"], np.zeros(2)
    held, goal = points(rec)
    old, T, wide, up = [np.array(v) for v in ad.JOBS[rec["meta"]["instr"]].old], len(raw), q[:, 0] - q[:, 1], held[:, 2] - held[0, 2]
    D1, D2 = held[0, :2] - old[0], [goal[0, :2] - old[1]]
    out = {c: np.zeros((T, 2)) for c in ("u", "a", "B", "w", "S", "seen", "aim")} | {c: np.zeros(T, bool) for c in ("over", "adding", "full", "cut", "open", "new")} | {"sent": raw.astype(np.float64)}
    B, w, S, o, aim, changed, over = zero, zero, zero, D1, D1, None, None
    seen, door, marks, goals, shut, news = held[0, :2], True, [(S, o)], [D2[-1]], [], []
    for i in range(T):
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
        step, r, was, grip = ONE * a, i + 1, changed, out["sent"][i, 6]
        B, w = B + step, STAY * w + GONE * step
        S = S + w
        if changed is not None:
            o = o + w
        elif grip > 0 and up[r] > ad.LIFT and wide[r] >= ad.GRIP_MIN:
            changed, aim = r, goal[r, :2] - old[1]
            D2.append(aim)
        # 门、认：账记完、换不换看完以后
        near, close = np.linalg.norm(held[r] - goal[r]) < BY_GOAL, lambda which, why: shut.append([which, r, why])
        many = len(news)
        if follow and changed is None:
            if door and (grip > 0 or np.linalg.norm(hand[r] - held[r]) < BY_HAND):
                door = False
                close(THING, WHY_SHUT[0] if grip > 0 else WHY_SHUT[1])
            if door and np.hypot(*(held[r, :2] - seen)) > MOVED:
                seen, aim = held[r, :2], held[r, :2] - old[0]
                o = aim
                news.append([THING, r, aim.tolist()])
        elif follow and was is None:
            seen, door = goal[r, :2], not near
            if near:
                close(GOAL, WHY_SHUT[3])
        elif follow:
            if door and (over is not None or near):
                door = False
                close(GOAL, WHY_SHUT[2] if over is not None else WHY_SHUT[1])
            if door and np.hypot(*(goal[r, :2] - seen)) > MOVED:
                seen, aim = goal[r, :2], goal[r, :2] - old[1]
                D2.append(aim)
                news.append([GOAL, r, aim.tolist()])
        out["a"][i], out["B"][i], out["w"][i], out["S"][i], out["over"][i] = a, B, w, S, over is not None
        out["open"][i], out["new"][i], out["seen"][i], out["aim"][i] = door, len(news) > many, seen, aim
        marks.append((S, o))
        goals.append(D2[-1])
    return out | {"D1": D1, "D2": D2, "changed": changed, "over_at": over, "marks": marks, "goals": goals, "shut": shut, "news": news}


def used(x, s):
    """走完第 s 步以后采样，两帧各自的目的地减数：每一帧减自己那时有效的；换以前那一帧和换的那一帧一起采的时候，也用换的时候新量的。"""
    L = x["changed"]
    return np.array([x["goals"][max(r, L) if L is not None and L <= s else r] for r in (max(s - 1, 0), s)])


def ledger(rec, x, follow):
    """命令、账、送进环境的、什么时候换、门和认：和重算的逐位比 → [(哪一条, 说明)]。N 那几列照 N 的核法，目标粗查这次不用。"""
    m, same = rec["meta"], hs.same
    bad = [b for b in wt.ledger(rec, x, True) if b[0] != "控制器的目标粗查"]
    if not follow:
        return bad + [("门和认", "冻结的那支有更新才有的记录")] * bool(m["heard"] is not None or set(FOLLOW_COLUMNS) & set(rec))
    say = lambda what, ok: None if ok else bad.append(("门和认", what))
    for c, y in (("open", "门开没开"), ("new", "这一步认了没有"), ("seen", "认的在哪"), ("aim", "要凑到的")):
        say(y, same(rec[f"again_{c}"], x[c]))
    say("每一帧的目的地减数", same(rec["again_goal"], np.array(x["goals"][1:])))
    say("采样时两帧的减数", same(rec["again_used"], np.array([used(x, y["step"] - 1) for y in m["feeds"]])))
    say("门第几步关、为什么关", m["heard"]["shut"] == x["shut"])
    say("认了几次、认成多少", m["heard"]["news"] == x["news"])
    return bad


def due(rec, x, slide, after):
    """该滑哪几步、为什么停，从自己的状态和执行过的爪子命令推 → ([第几步], 原因)。"""
    if slide is None:
        return [], "不滑"
    T, c = len(rec["action_cmd"]), rec["action_cmd"][:, 6]
    start = after if slide == THING else None if x["changed"] is None else x["changed"] + after
    if start is None:
        return [], WHY_STOP[3]
    stop = st.first_if(c > 0) if slide == THING else st.first_if(c < 0, x["changed"])      # 第一次合（张）的那一步照样滑，下一步起不滑
    steps = [s for s in range(start + 1, start + PARTS + 1) if s <= T and (stop is None or s <= stop)]
    return steps, WHY_STOP[0] if len(steps) == PARTS else (WHY_STOP[1 if slide == THING else 2] if stop is not None else WHY_STOP[4])


def slides(rec, x, line, vec):
    """滑得对。vec：这一段该是多少（另照公式算的）→ [(哪一条, 说明)]。"""
    m, bad, T = rec["meta"]["slid"], [], len(rec["action_cmd"])
    say = lambda what, ok: None if ok else bad.append(("滑", what))
    want, why = due(rec, x, line["slide"], line["after"])
    at, before, after = rec["slide_step"].tolist(), rec["slide_before"], rec["slide_after"]
    say("该滑哪几步", at == want and (np.flatnonzero(rec["slide_on"]) + 1).tolist() == want)
    say("滑了几段、为什么停", (m["pieces"], m["why"]) == (len(want), why))
    say("滑的是哪样、从第几步以后起", (m["what"], m["after"], m["name"]) == (line["slide"], line["after"], line["slide"] and ad.moved(line["instr"], line["slide"])))
    say("滑的那一层认的第几步拿起来，和中层的不同", m["lift"] == rec["meta"]["walk"]["changed"] == x["changed"])
    if line["slide"] is None:
        say("不该滑的却有", m["piece"] is None and before.shape == after.shape == (0, 79))
        return bad
    piece = np.array([vec[0], vec[1], 0.0]) / PARTS
    say("一段多少", m["piece"] == piece.tolist())
    if before.shape != (len(at), 79) or after.shape != before.shape or len(m["hits"]) != len(at) or any(not 1 <= s <= T for s in at):
        return bad + [("滑", "平移前后的状态没有记齐")]
    (a, b), (c, d) = (st.COLS[ad.moved(line["instr"], line["slide"]), w] for w in ("位置", "速度"))
    moved = before.copy()
    moved[:, a:b], moved[:, c:d] = moved[:, a:b] + piece, 0.0
    say("平移以前，不是上一步做完的那一份", all(hs.same(before[i], rec["flat"][s - 1]) for i, s in enumerate(at)))
    say("平移以后，不是照次序加上这一段", hs.same(moved, after))
    return bad


def reach_of(rec, k):
    """每一行真的水平偏差：(要抓的, 目的地)，[T+1, 2]，米。"""
    held, goal = points(rec)
    old = [np.array(v) for v in ad.JOBS[k].old]
    return held[:, :2] - old[0], goal[:, :2] - old[1]


def point(rec):
    """控制器收到的目标 − 0.05 × 实发的前三维 = 第一个小拍以前记的那个点，每一步每一轴。"""
    p = rec["again_point"]
    ok = p.shape == (len(rec["action_cmd"]), 3) and (np.abs(rec["goal_pos"] - 0.05 * rec["action_cmd"][:, :3] - p) < ENOUGH).all()
    return [] if ok else [("控制器的点", "和目标对不上")]


STEPS = ("action_cmd", "walk_raw", "walk_u", "walk_a", "walk_B", "walk_w", "walk_S", "walk_over", "walk_sent", "held", "sampled")      # 登记 s：到滑第一段的那一步为止
CALLS = ("walk_chunk", *wt.FULL)


def together(rec, base, x, line):
    """和 N 的原位同编号逐位比，到第一件会让它们分开的事为止 → ([(哪一条, 说明)], 整局比的没有, 比到第几行状态)。"""
    rule, m, b = "滑以前", rec["meta"], base["meta"]
    s, r = next(iter(rec["slide_step"].tolist()), None), x["news"][0][1] if x["news"] else None
    skip = {*wt.SKIP, *NEW_META, *(NAMED if line["way"] == AGAIN else ("file",) if line["slide"] else ())}
    if s is None and r is None:                                     # 从头到尾没有分开过
        rule = "整局逐位相同"
        cols = sorted({*rec, *base} - {"meta", *NEW_COLUMNS, *(FOLLOW_COLUMNS if line["way"] == AGAIN else ())})
        bad = [k for k in cols if k not in rec or k not in base or not hs.same(rec[k], base[k])]
        return [(rule, y) for y in bad + [f"meta 的 {k}" for k in sorted({*m, *b} - skip) if k not in m or k not in b or m[k] != b[k]]], True, len(rec["action_cmd"])
    first = r is not None and (s is None or r < s)                  # 更新在滑以前就认过：只比到那一次
    rows, n = (r, r) if first else (s - 1, s)
    bad = [k for k in hs.STATE_KEYS if not hs.same(rec[k][:rows + 1], base[k][:rows + 1])] + [k for k in STEPS if not hs.same(rec[k][:n], base[k][:n])]
    i, j = (sum(y["step"] <= n for y in z["samples"]) for z in (m, b))
    bad += ["采样的次数"] * (i != j) + [k for k in CALLS if not hs.same(rec[k][:i], base[k][:j])] + [f"meta 的 {k}" for k in ("samples", "feeds", "calls") if m[k][:i] != b[k][:j]]
    return [(rule, y) for y in bad], False, rows


def noise(rec, base):
    """随机流、采样在第几个任务步：和 N 的原位同编号，两边都有的每一次都相同 → ([(哪一条, 说明)], 比了几次)。"""
    a, b = bt.noise_of(rec), bt.noise_of(base)
    n = min(len(a), len(b))
    return [] if n and a[:n] == b[:n] else [("随机流", "同一次采样的摘要、任务步号")], n


def feeds(rec, x, vec, names, cfg):
    """每一次采样喂的五样，从真的状态和重算的减数另拼，先转成正式的格式再比字节和摘要 → ([(哪一条, 说明)], 比了几次)。"""
    from cerebel.evaluation.align_replay import KEYS, fed
    m, bad, j = rec["meta"], [], ad.JOBS[rec["meta"]["instr"]]
    objects, sites = m["state_objects"], m["state_sites"]
    i = objects.index(j.thing)
    for n, y in enumerate(m["feeds"]):
        s, frames = y["step"] - 1, []
        for r, away in zip((max(s - 1, 0), s), used(x, s)):
            f = {k: rec[f"state_{k}"][r].copy() for k in KEYS}
            S, o = x["marks"][r]
            f["eef_pos"][:2] = f["eef_pos"][:2] - S
            f["obj_pos"][i, :2] = f["obj_pos"][i, :2] - o
            for key, c in [("site_pos", sites.index(v)) for v in j.sites] or [("obj_pos", objects.index(j.goal))]:
                f[key][c, :2] = f[key][c, :2] - away
            frames.append(f)
        want = fed(frames, vec, names, cfg)
        d = [k for k in st.FED if y[k] != rs.digest(want[k])]
        d += [k for k, v in zip(wt.FULL, (want["proprio"], want["objects"][..., :3], want["sites"][..., :3])) if len(rec[k]) <= n or rec[k].dtype != v.dtype or rec[k][n].tobytes() != v.tobytes()]
        bad += [("喂的五样", k) for k in d]
    return sorted(set(bad)), len(m["feeds"])


COUNTS = {"局": "账、门、认，逐列重算（局）", "步": "账、门、认（步）", "滑": "该滑哪几步、为什么停（局）", "平移": "平移前后的整份状态（次）", "点": "控制器用的那个点（局）", "点 步": "控制器用的那个点（步）", "滑以前": "和 N 的原位同编号逐位比到分开为止（局）", "整局": "其中整局逐位相同的（局）", "起点": "起点，和 N 的原位同编号（局）", "随机流": "随机流，和 N 的原位同编号（局）", "随机流 次": "随机流（次采样）",
          "采样": "喂的五样，从真的状态另拼（次采样）", "历史": "真的历史（次采样）", "叫": "叫模型以前、以后，真的历史和当前状态（次采样）", "超过": "策略原来的有没有超过 ±1（局）", "没停": "没有一步是停着的，自己前后对得上（局）", "坏数": "非有限数（局）", "旧": "旧记录是不是该配的那一局（局）", "逐局": "另写的脚本，逐局比（支）"}


def check(rec, line, base, vec):
    """一局的全部核对，喂的五样除外 → {n：核了多少, bad, x：重算的, rows：和 N 比到第几行}。base：N 的原位同编号。遇到不过的接着核完，只有长度不对的没法往下核。"""
    n, m, T, follow = Counter(), rec["meta"], len(rec["action_cmd"]), line["way"] == AGAIN
    each = (*wt.COLUMNS, "slide_on", "again_point", *(FOLLOW_COLUMNS[:5] if follow else ()))
    bad = [("长度", y) for y in bt.lengths(rec)] + [("长度", k) for k in each if k not in rec or len(rec[k]) != T] + [("长度", k) for k in (*CALLS, *(FOLLOW_COLUMNS[5:] if follow else ())) if k not in rec or len(rec[k]) != len(m["samples"])]
    bad += [("长度", k) for k in ("slide_step", "slide_before", "slide_after") if k not in rec]
    if bad:
        return {"n": n, "bad": bad, "x": None, "rows": None}
    x = replay(rec, follow)
    bad += ledger(rec, x, follow) + slides(rec, x, line, vec) + point(rec)
    n.update({"局": 1, "步": T, "滑": 1, "平移": len(rec["slide_step"]), "点": 1, "点 步": T})
    d, all_, rows = together(rec, base, x, line)
    bad += d
    n.update({"滑以前": 1, "整局": all_})
    bad += wt.same_start(rec, base) + [("起点", v) for v in st.placed_check(rec, None)]
    n["起点"] += 1
    d, many = noise(rec, base)
    bad += d
    n.update({"随机流": 1, "随机流 次": many})
    bad += [("策略原来的超过 ±1", "有的步超过")] * bool((np.abs(rec["walk_raw"]) > 1).any()) + wt.truth(rec)
    n.update({"超过": 1, "历史": len(m["samples"]), "叫": len(m["calls"])})
    if [v["step"] for v in m["calls"]] != [v["step"] for v in m["samples"]]:
        bad.append(("采样", "叫模型的步和采样的步对不上"))
    plain = dict(rec, meta=dict(m, way=NOW))                        # 从头到尾不停，照"现在"推该停在哪：一步都没有
    bad += [("停" if rule in ("停在哪几步", "挪手的账") else rule, what) for rule, what in bt.alone(plain, plain, Counter())] + [("停", "有的步是停着的")] * bool((rec["held"] != 0).any())
    bad += [("非有限数", v) for v in bt.finite(rec, np.zeros(T, int))]
    n.update({"没停": 1, "坏数": 1})
    return {"n": n, "bad": bad, "x": x, "rows": rows}


def matched(rec, layout, way, k, e):
    """旧记录是不是该配的那一局 → 不对的。way：N 的边走边对，或者对准（J 的，后一半是 N 那次补的）。"""
    m = rec["meta"]
    mine = way == WALK or layout != HERE and e >= wt.HALF
    want = {"layout": layout, "way": way, "instr": k, "episode": e, "seed": ad.SEED + ad.STEP * k + e, "start": e % ad.STARTS, "file": f"steps/{layout}_{way}_i{k:02d}_ep{e:03d}.npz", "batch": (WALK if way == WALK else "align") if mine else "here" if layout == HERE else "moved", "git_dirty": False}
    return [f"{y} 不对" for y, v in want.items() if m.get(y) != v] + ["不是那个提交上跑的"] * (not str(m.get("git_commit", "")).startswith(N_COMMIT if mine else J_COMMIT))


# ======================================================================
# 一支一份
# ======================================================================
def slow(rec):
    """沿命令方向持续进展小（登记 h）→ (线第一次报在第几步, stalled 第一次报在第几步)。第一次合爪以后再张爪，从那一步起都不看；此前已经成功的不算。"""
    c, H, stop, T = np.clip(rec["action_cmd"][:, :3], -1, 1), 1000 * rec["state_eef_pos"], rec["held"] > 0, len(rec["held"])
    g, own = rec["action_cmd"][:, 6], np.flatnonzero(rec["own"] == 1)
    close, won = st.first_if(g > 0), int(own[0]) + 1 if len(own) else None
    end = (None if close is None else st.first_if(g < 0, close - 1)) or T + 1
    run, line = 0, None
    for s in range(WINDOW, T + 1):
        v = REACH_MM * c[s - WINDOW: s].sum(0)
        size = np.linalg.norm(v)
        low = not stop[s - WINDOW: s].any() and size >= NEED and float((H[s] - H[s - WINDOW]) @ v) / size / size < SLOWLY
        run = run + 1 if low else 0
        if run == LONG:
            line = s
            break
    stall = next((y["step"] for y in rec["meta"]["events"] if y["kind"] == "stalled" and y["step"] < end and (won is None or y["step"] <= won)), None)
    return None if line is None or line >= end or won is not None and won < line else line, stall


def longest(rec, a, b):
    """第 a ～ b − 1 行（从 0 数），手臂和爪子碰着的每一类，连着碰最久的一段 → {哪一类: [几步, 第几步, 到第几步]}，步从 1 数。"""
    k, B, C, S = rec["meta"]["instr"], rec["cap_bodies"].tolist(), rec["cap_contact_body"], rec["cap_contact_step"]
    robot, on = [x.startswith(st.ROBOT) for x in B], {}
    for s, (i, j) in zip(S.tolist(), C.tolist()):
        if a <= s < b and robot[i] != robot[j]:
            on.setdefault(wt.sort_of(B[j] if robot[i] else B[i], k), set()).add(s)
    out = {}
    for w in wt.BY_ARM:
        best, run = [0, None, None], 0
        for s in sorted(on.get(w, ())):
            run = run + 1 if s - 1 in on[w] else 1
            best = [run, s - run + 2, s + 1] if run > best[0] else best
        if best[0]:
            out[w] = best
    return out


def arm(rec, x=None, a=None):
    """一支。x：重算的账；a：这次滑的是哪样（要抓的、目的地），不滑的、旧记录没有。"""
    f, T, own = st.facts(rec), len(rec["action_cmd"]), np.flatnonzero(rec["own"] == 1)
    close, lift, leave, k = f["close"], f["lift"], f["leave"], rec["meta"]["instr"]
    end, ever = wt.knocked(rec)
    first, span = (0, T if close is None else close - 1), None if lift is None else (lift, T if leave is None else leave - 1)
    line, stall = slow(rec)
    out = {"success": f["success"], "at": int(own[0]) + 1 if len(own) else None, "close": close, "lift": lift, "leave": leave, "five": wt.FIVE[1 if close is None else 2 if lift is None else 3 if leave is None else 4], "kind": f["kind"], "fell": f["fell"], "bump": end, "ever": ever, "pushed": f["pushed"],
           "one": wt.arm_hits(rec, *first), "two": span and wt.arm_hits(rec, *span), "held": span and wt.held_hits(rec, *span), "empty": bool(span and span[0] >= span[1]), "run one": longest(rec, *first), "run two": span and longest(rec, *span), "line": line, "stall": stall}
    if a is None:
        return out
    m, at, L = rec["meta"]["slid"], rec["slide_step"].tolist(), x["changed"]
    if a == GOAL and len(at):                                       # 目的地自己被推多远：减掉一共滑的那一段
        i, piece = rec["meta"]["state_objects"].index(ad.JOBS[k].goal), np.array(m["piece"])
        out["pushed"] = 1000 * float(np.linalg.norm(rec["state_obj_pos"][-1, i] - rec["state_obj_pos"][0, i] - len(at) * piece))
    off, S = reach_of(rec, k)[a == GOAL], np.concatenate([np.zeros((1, 2)), x["S"]])
    event = close if a == THING else x["over_at"]
    gap = lambda r: float(np.hypot(*(off[r] - S[r])))
    hit = next((r for r in range(at[-1], (event or T + 1)) if gap(r) < ARRIVED), None) if at else None
    door = next(([r, why] for which, r, why in x["shut"] if which == a), None)
    here = [rec[f"slide_{c}"][:, slice(*st.COLS[m["name"], "位置"])] for c in ("before", "after")]
    apart = [1000 * float(np.linalg.norm(v)) for v in here[0][1:] - here[1][:-1]]      # 上一次平移以后、这一次平移以前，物理自己走掉的
    return out | {"changed": L, "over": x["over_at"], "event": event, "lag": None if event is None else 1000 * gap(event - 1), "arrive": None if hit is None else hit - at[0] + 1, "pieces": len(at), "first": at[0] if at else None, "why": m["why"], "door": door, "through": None if door is None else sum(s <= door[0] for s in at), "news": len(x["news"]),
                  "robot": any(ROBOT_ROOT in h for h in m["hits"]), "other": any(set(h) - {ROBOT_ROOT} for h in m["hits"]), "drift": max(apart, default=0.0) if at else None}


BASE_KEYS = ("success", "at", "close", "lift", "leave", "five", "kind", "fell", "bump", "ever", "pushed", "one", "two", "held", "empty", "run one", "run two", "line", "stall")
MINE_KEYS = ("changed", "over", "event", "lag", "arrive", "pieces", "first", "why", "door", "through", "news", "robot", "other", "drift")
KEY_SAY = dict(zip((*BASE_KEYS, *MINE_KEYS), ("做没做成", "第一次成立在第几步", "合爪", "拿起来", "张爪", "五类里的哪一类", "没做成的是哪样", "掉过没有", "碰倒别的，末帧", "碰倒别的，途中", "目的地被推多远", "第一段碰着什么", "第二段碰着什么", "手里的碰着什么", "第二段是不是空的", "第一段连着碰几步", "第二段连着碰几步", "进展小报在第几步", "stalled 报在第几步",
                                              "第几步换", "第几步起不加", "数到哪件事", "还差多少", "第几步到", "滑了几段", "第几步滑第一段", "为什么停", "门第几步关、为什么", "关门时滑了几段", "认了几次", "滑的时候碰着机器人", "滑的时候碰着别的", "自己走掉多少")))


def landed(rec, other, k):
    """去抓的，滑满了、没碰着、没自己走掉的：最后一次平移以后，要抓的离 N 一开始就挪好那一局开局的地方水平多远（毫米）。"""
    i, name_ = rec["meta"]["state_objects"].index(ad.JOBS[k].thing), ad.JOBS[k].thing
    at = rec["slide_after"][-1, slice(*st.COLS[name_, "位置"])]
    return 1000 * float(np.hypot(*(at[:2] - other["state_obj_pos"][0, i, :2])))


# ======================================================================
# 报表里的数
# ======================================================================
half, nine, have = wt.half, wt.nine, wt.have


def picks():
    return np.random.default_rng(SEED_DRAW).integers(0, ad.STARTS, (wt.DRAWS, len(INSTR), ad.STARTS))


def pair(cells, one_, two):
    """[(格, 指令, 前者, 后者)]。one_、two：场景 → 哪一支。"""
    return [(cell_of(a, k), k, one_(a), two(a)) for a, k in cells]


KNOCK = "碰倒别的 更新 − 冻结"


def tests(rows, when, pick):
    at = lambda i, way: lambda a: arm_of(a, when[a][i], way)
    C = {"一": wt.contrast(rows, pair(GRAB, at(0, AGAIN), at(0, WALK)), pick, most=FEW), "二": wt.contrast(rows, pair(CARRY, at(0, AGAIN), at(0, WALK)), pick, most=FEW), "三": wt.contrast(rows, pair(GRAB, at(0, AGAIN), start_of), pick), "四": wt.contrast(rows, pair(CARRY, at(0, AGAIN), start_of), pick), "五": wt.contrast(rows, pair(CELLS, at(0, AGAIN), start_of), pick, "bump")}
    for i, w in enumerate(LEVELS):
        for a, cells in ((THING, GRAB), (GOAL, CARRY)):
            if i:
                C |= {f"{w} {PLACE[a]} {say}": wt.contrast(rows, pair(cells, at(i, AGAIN), two), pick, most=FEW) for say, two in (("更新 − 冻结", at(i, WALK)), ("更新 − 一开始就挪好的", start_of), ("更新 − 主要的更新", at(0, AGAIN)))}
    C[KNOCK] = wt.contrast(rows, pair(CELLS, at(0, AGAIN), at(0, WALK)), pick, "bump", most=FEW)      # 碰倒的配两遍，这是对冻结的那一遍
    return C, {i: passes(C[i], i) for i in LINE}


def passes(c, i):
    """正好碰线算没过；没有区间也算没过。"""
    end = c["hi" if i == "五" else "lo"]
    return bool(end is not None and (end < LINE[i] if i == "五" else end > LINE[i]))


def won_table(rows, when):
    """每一格、每一支做成多少：全部的，和大家都有的前 FEW 个。"""
    out = {}
    for a, k in CELLS:
        mine, c = [r for r in rows if r["instr"] == k], {}
        for label, key in [*((f"{w} {SAY[way]}", arm_of(a, when[a][i], way)) for i, w in enumerate(LEVELS) for way in (AGAIN, WALK)), (SAY["start"], start_of(a)), (SAY["here"], HERE)]:
            for part, few in (("", 10 ** 9), (" 前", FEW)):
                g = have([r["arms"].get(key) for r in mine if r["episode"] < few])
                c[label + part] = {"n": len(g), "won": sum(x["success"] for x in g)}
        out[cell_of(a, k)] = c
    return out


def arms_of(rows, a, k, when, few=None):
    """这一格这次跑的六支 → [(哪一档, 哪一支, [一局一份])]。"""
    return [(w, way, have([r["arms"].get(arm_of(a, when[a][i], way)) for r in rows if r["instr"] == k and (few is None or r["episode"] < few)])) for i, w in enumerate(LEVELS) for way in (AGAIN, WALK)]


def time_table(rows, when):
    """来没来得及；门；滑了几段；滑的时候碰着；进展小；没做成的、用不上的；碰倒：每一格、每一档、每一支。"""
    out = {}
    for a, k in CELLS:
        asked = {way: sum(r["instr"] == k for r in rows if way == AGAIN or r["episode"] < FEW) for way in (AGAIN, WALK)}
        for w, way, g in arms_of(rows, a, k, when):
            col = lambda c, g=g: have([x[c] for x in g])
            lag, news, started = col("lag"), col("news"), [x for x in g if x["pieces"]]
            c = {"n": len(g), "event": len(lag), "lag mid": half(lag), "lag nine": nine(lag), "in 5": sum(v <= NEAR_MM for v in lag), "in 10": sum(v <= FAR_MM for v in lag), "started": len(started), "arrive": len(col("arrive")), "arrive mid": half(col("arrive")), "missed": sum(x["arrive"] is None for x in started)}
            c |= {f"why {y}": sum(x["why"] == y for x in g) for y in WHY_STOP} | {"robot": sum(x["robot"] for x in g), "other": sum(x["other"] for x in g), "drift": max(col("drift"), default=None), "drifted": sum(v >= DRIFT for v in col("drift"))}
            if way == AGAIN:
                shut = col("door")
                c |= {f"door {y}": sum(d[1] == y for d in shut) for y in WHY_SHUT} | {"door open": len(g) - len(shut), "door mid": half([d[0] for d in shut]), "through": sum(x["door"] is not None and x["through"] == PARTS for x in g), "half way": sum(x["door"] is not None and 0 < x["through"] < PARTS for x in g), "before": sum(x["door"] is not None and x["through"] == 0 for x in g), "news mid": half(news), "news max": max(news, default=None), "news none": sum(v == 0 for v in news)}
            c |= {f"one {y}": sum(y in x["one"] for x in g) for y in wt.BY_ARM} | {"lifted": sum(x["lift"] is not None for x in g)} | {f"two {y}": sum(y in (x["two"] or ()) for x in g) for y in wt.BY_ARM}
            late = lambda c, g=g: [x for x in g if x[c] is not None]
            c |= {"line": len(late("line")), "line won": sum(x["success"] for x in late("line")), "stall": len(late("stall")), "stall won": sum(x["success"] for x in late("stall")), "both": sum(x["line"] is not None and x["stall"] is not None for x in g)}
            c |= tail(g, asked[way] if w == LEVELS[0] else asked[WALK])
            out[f"{cell_of(a, k)} {w} {way}"] = c
        g = have([r["arms"].get(start_of(a)) for r in rows if r["instr"] == k])
        out[f"{cell_of(a, k)} start"] = tail(g, asked[AGAIN]) | {"n": len(g), "line": sum(x["line"] is not None for x in g), "line won": sum(x["line"] is not None and x["success"] for x in g), "stall": sum(x["stall"] is not None for x in g), "stall won": sum(x["stall"] is not None and x["success"] for x in g)}
    return out


def tail(g, asked):
    """没做成的四样、掉过、五类、碰倒、目的地被推。"""
    v = have([y["pushed"] for y in g])
    return {f"kind {x}": sum(y["kind"] == x for y in g) for x in st.KINDS} | {f"five {x}": asked - len(g) if x == wt.FIVE[0] else sum(y["five"] == x for y in g) for x in wt.FIVE} | {"fell": sum(y["fell"] for y in g), "bump": sum(y["bump"] for y in g), "ever": sum(y["ever"] for y in g), "back": sum(y["ever"] and not y["bump"] for y in g), "pushed": len(v), "pushed mid": half(v), "pushed far": sum(x >= ad.BUMP_MM for x in v)}


VERSUS = {"对一开始就挪好的": (start_of, None), "对冻结": (None, "few")}      # 主要的五格配两遍：400 个；前 200 个


def met(rows, when, how):
    """主要的那一档，更新和另一支配好的 → {格: [(编号, 更新, 另一支)]}。"""
    two, few = VERSUS[how]
    other = lambda a: two(a) if two else arm_of(a, when[a][0], WALK)
    return {(a, k): [(r["episode"], r["arms"][arm_of(a, when[a][0], AGAIN)], r["arms"][other(a)]) for r in rows if r["instr"] == k and (few is None or r["episode"] < FEW) and r["arms"].get(arm_of(a, when[a][0], AGAIN)) and r["arms"].get(other(a))] for a, k in CELLS}


def road(P):
    """路上碰着什么，配对：{第一段 / 第二段 / 手里的: {n, 缺, 各样: {两支都有, 多出来的, 没有了的}}}。照 N 的分段。"""
    out = {}
    for (a, k), g in P.items():
        g = [(x, y) for _, x, y in g]
        up = [(x, y) for x, y in g if x["lift"] is not None and y["lift"] is not None]
        lack = {"只有更新拿起来过": sum(x["lift"] is not None and y["lift"] is None for x, y in g), "只有另一支拿起来过": sum(x["lift"] is None and y["lift"] is not None for x, y in g), "都没拿起来过": sum(x["lift"] is None and y["lift"] is None for x, y in g)}
        tally = lambda g, key, kinds: {w: {"both": sum(w in x[key] and w in y[key] for x, y in g), "more": sum(w in x[key] and w not in y[key] for x, y in g), "less": sum(w not in x[key] and w in y[key] for x, y in g)} for w in kinds}
        out[cell_of(a, k)] = {"第一段": {"n": len(g), **tally(g, "one", wt.BY_ARM)}, "第二段": {"n": len(up), "空的": [sum(x["empty"] for x, _ in up), sum(y["empty"] for _, y in up)], **lack, **tally(up, "two", wt.BY_ARM)}, "手里的": {"n": len(up), **tally(up, "held", wt.BY_HELD[k])}}
    return out


def leaning(P, most=3):
    """两支都碰过同一类的里，连着碰得最久的几局，按两支里较长的那一个排 → {格: [[编号, 哪一段, 哪一类, 较长的是哪一支, [更新：几步、从、到], [另一支], 更新做成没有, 另一支做成没有]]}。"""
    out = {}
    for (a, k), g in P.items():
        found = []
        for e, x, y in g:
            for part, key in (("第一段", "run one"), ("第二段", "run two")):
                for w in wt.BY_ARM:
                    if w in (x[key] or {}) and w in (y[key] or {}):
                        p, q = x[key][w], y[key][w]
                        found.append([e, part, w, "更新" if p[0] > q[0] else "另一支" if p[0] < q[0] else "一样长", p, q, x["success"], y["success"]])
        found.sort(key=lambda v: (-max(v[4][0], v[5][0]), v[0], v[1], wt.BY_ARM.index(v[2])))
        out[cell_of(a, k)] = found[:most]
    return out


def bottle(rows, when):
    """去抓酒瓶：往 −y 滑（挪）15 毫米以上的和其余的，每一支做成多少，第一段先碰过柜子或酒架的、其中没做成的。"""
    hit, out = lambda x: bool({"柜子", "酒架"} & set(x["one"])), {}
    arms = [*((f"{w} {SAY[way]}", arm_of(THING, when[THING][i], way)) for i, w in enumerate(LEVELS) for way in (AGAIN, WALK)), (SAY["start"], start_of(THING))]
    mine = [r for r in rows if r["instr"] == 2 and r["offset"].get(THING)]
    for w, g in (("往 −y 15 毫米以上", [r for r in mine if r["offset"][THING][1] <= SIDE]), ("其余的", [r for r in mine if r["offset"][THING][1] > SIDE]), ("合起来", mine)):
        for label, key in arms:
            v = have([r["arms"].get(key) for r in g])
            out[f"{w} {label}"] = {"n": len(v), "做成": sum(x["success"] for x in v), "先碰过": sum(hit(x) for x in v), "碰过没做成": sum(hit(x) and not x["success"] for x in v)}
    return out


def uneven(rows, when):
    """两支滑的段数、起滑的步不一样的 → [[格, 哪一档, 编号, 更新：几段、第几步起, 冻结：几段、第几步起]]。"""
    out = []
    for a, k in CELLS:
        for i, w in enumerate(LEVELS):
            for r in rows:
                x, y = r["arms"].get(arm_of(a, when[a][i], AGAIN)), r["arms"].get(arm_of(a, when[a][i], WALK))
                if r["instr"] == k and x and y and (x["pieces"], x["first"]) != (y["pieces"], y["first"]):
                    out.append([cell_of(a, k), w, r["episode"], [x["pieces"], x["first"]], [y["pieces"], y["first"]]])
    return out


def report(rows, when):
    C, ok = tests(rows, when, picks())
    P = {how: met(rows, when, how) for how in VERSUS}
    far = {cell_of(THING, k): [v for r in rows if r["instr"] == k for v in r["landed"]] for _, k in GRAB}
    return {"tests": C, "ok": ok, "passed": all(ok.values()), "won": won_table(rows, when), "time": time_table(rows, when), "road": {how: road(p) for how, p in P.items()}, "long": {how: leaning(p) for how, p in P.items()}, "bottle": bottle(rows, when), "uneven": uneven(rows, when),
            "still": [[r["instr"], r["episode"], *v] for r in rows for v in r["still"]], "landed": {c: {"n": len(v), "mid": half(v), "max": max(v, default=None)} for c, v in far.items()}}


def familiar(rows):
    """拿 N、J 的旧记录对自己的数法 → 同 KNOWN 的样子。"""
    g = lambda who, a: have([r["old"].get(f"{who}_{a}") for r in rows])
    every = {who: [x for a in (HERE, THING, GOAL) for x in g(who, a)] for who in ("N", "J")}
    return {"做成": {a: (sum(x["success"] for x in g("N", a)), len(g("N", a))) for a in (HERE, THING, GOAL)}, "进展小": tuple(sum(x["line"] is not None for x in every[w]) for w in ("N", "J")), "stalled": tuple(sum(x["stall"] is not None for x in every[w]) for w in ("N", "J"))}


def brief(rec):
    """旧记录只要这三样。"""
    line, stall = slow(rec)
    return {"success": bool((rec["own"] == 1).any()), "line": line, "stall": stall}


def steps_of(rows):
    """逐局的每一项，另写的脚本要一个一个对上 → {支: […]}。"""
    out = {f"{w} #{r['instr']} {r['episode']}": None if x is None else [x[c] for c in BASE_KEYS] + [x.get(c) for c in MINE_KEYS] for r in rows for w, x in r["arms"].items()}
    return out | {f"旧 {w} #{r['instr']} {r['episode']}": None if x is None else [x["success"], x["line"], x["stall"]] for r in rows for w, x in r["old"].items()}


# ======================================================================
# 预测、读法、摊平
# ======================================================================
CANNOT, within = wt.CANNOT, wt.within


def predictions(R):
    """按点估计、不舍入判，区间含两端；几件事连着写的都对才算成立。"""
    d, ok = {i: R["tests"][i]["diff"] for i in LINE}, R["ok"]
    late = R["tests"][f"{LEVELS[2]} {PLACE[THING]} 更新 − 主要的更新"]["diff"]
    less = None if late is None else -late
    told = {k: R["time"][f"{cell_of(THING, k)} {LEVELS[0]} {AGAIN}"]["line"] for _, k in GRAB}
    all_ = sum(told.values())
    share = Fraction(100 * told[2], all_) if all_ else None
    say = lambda *v: CANNOT if any(x is None for x, *_ in v) else "成立" if all(within(*x) if len(x) == 3 else x[0] for x in v) else "不成立"
    num = lambda v, f="+.2f": "—" if v is None else format(float(v), f)
    gate = lambda i: f"{num(d[i])}，第{i}条{'过' if ok[i] else '没过'}"
    seven = f"{told[2]}/{all_}" + (f" = {num(share, '.1f')}%" if all_ else "，一局都没报")
    line = lambda who, i, w, a, b, must=True: [f"{who} {'一二三四五'.index(i) + 1}", w, gate(i), say((ok[i] is must,), (d[i], a, b))]
    wine = lambda: "不成立" if share is None else say((share, 80, 100))      # 一局都没报不算对
    return [line("Claude", "一", "第一条过，差在 +42～+65", 42, 65), line("Claude", "二", "第二条过，差在 +48～+75", 48, 75), line("Claude", "三", "第三条过，差在 −3.5～+2", "-7/2", 2), line("Claude", "四", "第四条过，差在 −4.5～+1", "-9/2", 1), line("Claude", "五", "第五条过，差在 −1.5～+1.5", "-3/2", "3/2"),
            ["Claude 6", "去抓，更新在第 20 步起滑比第 10 步起滑少做成 12～40", num(less), say((less, 12, 40))], ["Claude 7", "更新、第 10 步起滑，进展小报过的八成以上在酒瓶那一格；一局都没报不算对", seven, wine()],
            line("Astra", "一", "第一条过，差 +31～+62", 31, 62), line("Astra", "二", "第二条过，差 +34～+66", 34, 66), line("Astra", "三", "第三条过，差 −3～+2", -3, 2), line("Astra", "四", "第四条没过，差 −10～−2", -10, -2, False), line("Astra", "五", "第五条过，差 −0.8～+1.5", "-4/5", "3/2"),
            ["Astra 6", "少 14～36", num(less), say((less, 14, 36))], ["Astra 7", "有报的，而且酒瓶占 80% 以上", seven, wine()]]


def reading(R):
    """第 7 节，事先说好怎么读 → [[看到什么, 怎么读]]。"""
    ok, out = R["ok"], []
    if all(ok.values()):
        out.append(["五条都过", "半路滑开一次，只要不太晚，边走边对重新量就跟得上。只列作候选，和 N 一起商量写不写开关。下一步才谈误差和延迟"])
    if ok["一"] and ok["二"] and not (ok["三"] and ok["四"]):
        out.append([f"一、二过，{'、'.join(i for i in ('三', '四') if not ok[i])}没过", "救得回来，没证明赶得上一开始就知道的。列是来不及、门关早了，还是别的"])
    if not (ok["一"] and ok["二"]):
        out.append([f"第{'、'.join(i for i in ('一', '二') if not ok[i])}条没过", "没证明比冻结多救回 10 个百分点以上，先查为什么，不往下做"])
    if not ok["五"]:
        out.append(["第五条没过", "没证明不多碰倒，不用"])
    return out


def numbers(R):
    """报表里的数，摊平成 {名字: 数}：另写的脚本从原始记录重算，要全都对得上。"""
    out = {}

    def put(head, v):
        for k, x in v.items():
            put(f"{head} {k}", x) if isinstance(x, dict) else out.__setitem__(f"{head} {k}", x)
    put("P", R)
    return wt.tame(out | {f"预测 {w}": v for w, _, _, v in predictions(R)})


# ======================================================================
# 报表
# ======================================================================
def lines(R, when):
    C, W, Z, out = R["tests"], R["won"], R["time"], []
    pc = lambda v, f="+.1f": "—" if v is None else format(float(v), f)
    span = lambda c: f"没有区间：{c['empty']} 次重抽有的格一对都没抽到" if c["empty"] else f"{pc(c['lo'])}～{pc(c['hi'])}"
    mm, tick, small = lambda v, f=".1f": "—" if v is None else format(v, f), lambda b: "过" if b else "**没过**", lambda p: format(float(p), ".4f")
    share = lambda a, b: f"{100 * a / b:.0f}%" if b else "—"
    late_ = lambda a: "、".join(f"第 {t} 步" if a == THING else "拿起来就滑" if t == 0 else f"再过 {t} 步" for t in when[a])
    say = {"一": f"去抓，救得回来：更新 − 冻结，#1、#2、#7 等权，前 {FEW} 个", "二": f"拿着走，救得回来：更新 − 冻结，#7、#9 等权，前 {FEW} 个", "三": "去抓，跟得上：更新 − 一开始就挪好的 N", "四": "拿着走，跟得上：更新 − 一开始就挪好的 N", "五": "碰倒别的：更新 − 一开始就挪好的 N，五格等权"}
    line = lambda c: [c["n"], f"{c['a']} / {c['b']}", pc(c["diff"]), span(c), c["lost"], c["won"]]
    head = ["几对", "前者 / 后者", "差（百分点）", "95% 区间", "后者有、前者没有", "前者有、后者没有"]
    out += ["## 五条", "", f"都过才算过，都只看主要的那两行：去抓{late_(THING).split('、')[0]}起滑，{late_(GOAL).split('、')[0]}。过没过拿精确分数判，正好碰线算没过。第三、四条比的是“一开始就挪好”那种情形的水平，不是同一个终点。没过线只说没证明，不说更差。第五条只看末帧，过了不说安全。", "",
            *hs.table(["", *head, "过线", "判的那一端", ""], [[f"**{i}、{say[i]}**", *line(C[i]), f"{'上界低于' if i == '五' else '下界高于'} {LINE[i]:+d}", pc(C[i]["hi" if i == "五" else "lo"], "+.3f"), tick(R["ok"][i])] for i in LINE])]
    out += ["## 照第 7 节怎么读", "", *hs.table(["看到什么", "怎么读"], reading(R))]
    won = lambda x: f"{x['won']}/{x['n']}"
    out += ["## 做成：每一格", "", "主要的，用上的全部编号。", "", *hs.table(["", "更新", "冻结", SAY["start"], SAY["here"]], [[name(*c), *(won(W[cell_of(*c)][w]) for w in (f"{LEVELS[0]} 更新", f"{LEVELS[0]} 冻结", SAY["start"], SAY["here"]))] for c in CELLS]),
            f"三个时刻并排，都只用大家都有的前 {FEW} 个。去抓：{late_(THING)}；拿着走：{late_(GOAL)}。只画“多晚就来不及”，不当判据。", "", *hs.table(["", *(f"{w} {SAY[way]}" for w in LEVELS for way in (AGAIN, WALK)), SAY["start"], SAY["here"]], [[name(*c), *(won(W[cell_of(*c)][f"{w} {SAY[way]} 前"]) for w in LEVELS for way in (AGAIN, WALK)), won(W[cell_of(*c)][f"{SAY['start']} 前"]), won(W[cell_of(*c)][f"{SAY['here']} 前"])] for c in CELLS])]
    each = lambda i: [[name(*c), *line(C[i]["each"][cell_of(*c)]), small(C[i]["each"][cell_of(*c)]["p"]), small(C[i]["each"][cell_of(*c)]["flip"])] for c in CELLS if cell_of(*c) in C[i]["each"]]
    every = {"一": f"主要的，去抓：更新 − 冻结（前 {FEW} 个）", "二": f"主要的，拿着走：更新 − 冻结（前 {FEW} 个）", "三": "主要的，去抓：更新 − 一开始就挪好的 N", "四": "主要的，拿着走：更新 − 一开始就挪好的 N"} | {i: f"{i}（前 {FEW} 个）" for i in C if i not in (*LINE, KNOCK)}
    out += ["## 做成：每一格自己的差", "", "只描述，没有校正，不当判据。McNemar 是精确检验；翻符号按起点整簇，精确算。", "", *hs.table(["", *head, "McNemar", "翻符号"], [r for i, w in every.items() for r in ([[f"**{w}，等权**", *line(C[i]), "", ""]] + each(i))])]
    rows_ = [(c, w, way, Z[f"{cell_of(*c)} {w} {way}"]) for c in CELLS for w in LEVELS for way in (AGAIN, WALK)]
    tag = lambda c, w, way: [name(*c), f"{w} {SAY[way]}"]
    out += ["## 来没来得及", "", "还差多少：第一次合爪（去抓）、换过以后第一次张爪（拿着走）那条命令执行以前，那样东西真的偏差和 S 差几毫米。S 第几步到：滑第一段那一步算第 1 步，滑完或者停滑以后第一次差不到 1 毫米；只看到合爪、张爪以前。都是照账算的，不是手真的到了哪里。", "",
            *hs.table(["", "", "几局", "合过爪（张过爪）的", "还差，毫米：中位 / 九成", "5 毫米以内", "10 毫米以内", "滑过的", "S 第几步到（中位）", "到了的 / 没到的"], [[*tag(c, w, y), x["n"], x["event"], f"{mm(x['lag mid'])} / {mm(x['lag nine'])}", share(x["in 5"], x["event"]), share(x["in 10"], x["event"]), x["started"], mm(x["arrive mid"], ".0f"), f"{x['arrive']} / {x['missed']}"] for c, w, y, x in rows_]),
            "滑了几段、为什么停；滑的时候那样东西碰着什么（平移完看接触表，桌子不算，一局里有一次就算）；两次平移之间自己走掉的。", "",
            *hs.table(["", "", *WHY_STOP, "碰着机器人", "碰着别的", "自己走掉最多，毫米", f"{DRIFT} 毫米以上的"], [[*tag(c, w, y), *(x[f"why {v}"] for v in WHY_STOP), x["robot"], x["other"], mm(x["drift"], ".4f"), x["drifted"]] for c, w, y, x in rows_]),
            "门（只有更新有）：第几步关、为什么关，关的时候滑完没有；认过几次。", "",
            *hs.table(["", "", "第几步关（中位）", *(f"因为{v}" for v in WHY_SHUT), "一直开着", "关的时候滑满了", "滑到一半", "还没滑", "认过几次：中位 / 最多", "一次没认的"], [[*tag(c, w, y), mm(x["door mid"], ".0f"), *(x[f"door {v}"] for v in WHY_SHUT), x["door open"], x["through"], x["half way"], x["before"], f"{mm(x['news mid'], '.0f')} / {x['news max']}", x["news none"]] for c, w, y, x in rows_ if y == AGAIN])]
    full, calm = {cell_of(*c): name(*c) for c in CELLS}, {}
    for k, e, which, s, *_ in R["still"]:
        calm.setdefault((k, e, which), []).append(s)
    out += [f"没人滑的 {STILL} 那一批里，自己认过的：" + ("；".join(f"#{k} 的 {e} 号，{ {THING: '要抓的', GOAL: '目的地'}[which]}，第 {v[0]} 步起，认了 {len(v)} 次" for (k, e, which), v in calm.items()) or "没有") + "。", "", "去抓的，滑满了、没碰着、没自己走掉的，滑完离 N 一开始挪好的地方多远（毫米，只描述）：" + "；".join(f"{full[c]} {x['n']} 局，中位 {mm(x['mid'], '.4f')}，最多 {mm(x['max'], '.4f')}" for c, x in R["landed"].items()) + "。", "",
            f"两支滑的段数、起滑的步不一样的 {len(R['uneven'])} 对，不剔除：", "", *hs.table(["", "", "编号", "更新：几段，第几步起", "冻结：几段，第几步起"], [[full[c], w, e, *("没有滑" if not v[0] else f"{v[0]}，{v[1]}" for v in (p, q))] for c, w, e, p, q in R["uneven"]])]
    cut = lambda x, w: f"{x[w]['both']}，+{x[w]['more']}，−{x[w]['less']}" if w in x else "没有记"
    for how, two in (("对一开始就挪好的", f"“{SAY['start']}”"), ("对冻结", f"“冻结”（前 {FEW} 个）")):
        D = R["road"][how]
        out += [f"## 路上碰着什么：更新和{two}配对", "", "主要的五格。每格三个数：两支都碰过的，更新多出来的，没有了的（局）。", "", "手臂和爪子，第一段：从起步到第一次要合爪的那一步以前。", "", *hs.table(["", "几对", *wt.BY_ARM], [[name(*c), x["n"], *(cut(x, w) for w in wt.BY_ARM)] for c in CELLS for x in [D[cell_of(*c)]["第一段"]]]),
                "手臂和爪子，第二段：从拿起来到第一次要张爪的那一步以前，只在两支都拿起来过的编号上配；空的 = 刚拿起来下一步就张了。", "", *hs.table(["", "几对", "空的：更新 / 另一支", "只有更新拿起来过", "只有另一支拿起来过", "都没拿起来过", *wt.BY_ARM], [[name(*c), x["n"], f"{x['空的'][0]} / {x['空的'][1]}", x["只有更新拿起来过"], x["只有另一支拿起来过"], x["都没拿起来过"], *(cut(x, w) for w in wt.BY_ARM)] for c in CELLS for x in [D[cell_of(*c)]["第二段"]]]),
                "手里的东西，第二段：接触记录里东西碰东西只有碗那一边的，#1、#9 手里就是碗；#2、#7 只查得到碰没碰碗，别的没有记。#1 的目的地在炉子上，归炉子。", "", *hs.table(["", "几对", *(kinds := (*wt.FIXED, wt.OTHER, wt.TARGET, wt.TABLE_))], [[name(*c), x["n"], *("归炉子" if (c[1], w) == (1, wt.TARGET) else cut(x, w) + ("（只有碗）" if w in x and c[1] in (2, 7) else "") for w in kinds)] for c in CELLS for x in [D[cell_of(*c)]["手里的"]]]),
                "两支都碰过同一类的里，连着碰得最久的，每格三局，按两支里较长的那一个排：", "", *hs.table(["", "编号", "哪一段", "碰着", "较长的是", "更新：几步（从～到）", "另一支：几步（从～到）", "更新做成", "另一支做成"], [[name(*c), e, part, w, two if who == "另一支" else who, *(f"{v[0]}（{v[1]}～{v[2]}）" for v in (p, q)), "做成" if s else "没做成", "做成" if t else "没做成"] for c in CELLS for e, part, w, who, p, q, s, t in R["long"][how][cell_of(*c)]])]
    out += ["## 路上碰着什么：晚的两档，各自几局", "", "手臂和爪子，不配对。分母：第一段是用上的几局，第二段是拿起来过的几局。", "", *hs.table(["", "", "几局", *(f"第一段：{w}" for w in wt.BY_ARM), "拿起来过的", *(f"第二段：{w}" for w in wt.BY_ARM)], [[*tag(c, w, y), x["n"], *(x[f"one {v}"] for v in wt.BY_ARM), x["lifted"], *(x[f"two {v}"] for v in wt.BY_ARM)] for c, w, y, x in rows_ if w != LEVELS[0]])]
    tail_ = [*((*tag(c, w, y), x) for c, w, y, x in rows_), *((name(*c), SAY["start"], Z[f"{cell_of(*c)} start"]) for c in CELLS)]
    tail_.sort(key=lambda v: [name(*c) for c in CELLS].index(v[0]))
    out += ["## 碰倒别的；目的地自己被推多远", "", "挪了 20 毫米以上，或者歪了 30 度以上。途中 = 任何一帧；回来了 = 途中有、末帧没有。目的地被推多远，滑掉的那一段已经减掉。", "", *hs.table(["", "", "末帧", "途中", "回来了", "目的地被推，毫米（中位）", "其中 20 毫米以上"], [[a, b, x["bump"], x["ever"], x["back"], mm(x["pushed mid"]), x["pushed far"] if x["pushed"] else "—"] for a, b, x in tail_]),
            *hs.table(["第五条，每一格", *head, "McNemar", "翻符号"], each("五")), *hs.table([f"末帧，更新 − 冻结（前 {FEW} 个），只描述", *head, "McNemar", "翻符号"], [["**五格等权**", *line(C[KNOCK]), "", ""], *each(KNOCK)])]
    B = R["bottle"]
    out += ["## 去抓酒瓶单列", "", "先碰过 = 第一次合爪以前，手臂或爪子碰过柜子或酒架。往 −y = 往柜子、酒架那边。不当判据。", "", *hs.table(["", "几局", "做成", "先碰过", "碰过没做成"], [[w, x["n"], x["做成"], x["先碰过"], x["碰过没做成"]] for w, x in B.items()])]
    out += ["## 沿命令方向持续进展小的，和中间层原来的 stalled", "", "同一个窗口：从开局看到第一次合爪以后再张爪以前。只数，不进控制，不说看得出受阻。", "", *hs.table(["", "", "一共几局", "进展小：几局", "后来做成", "stalled：几局", "后来做成"], [[a, b, x["n"], x["line"], x["line won"], x["stall"], x["stall won"]] for a, b, x in tail_])]
    out += ["## 用不上的局、没做成的分四样", "", "五类互相不重，加起来是清单的全部。没做成的照 J 分。", "", *hs.table(["", "", *wt.FIVE, *(f"没做成：{x}" for x in st.KINDS), "掉过东西的（做没做成都算）"], [[a, b, *(x[f"five {y}"] for y in wt.FIVE), *(x[f"kind {y}"] for y in st.KINDS), x["fell"]] for a, b, x in tail_])]
    return out + ["## 预测", "", *hs.table(["", "内容", "数", "判定"], predictions(R))]


if __name__ == "__main__":
    from cerebel.evaluation import again_synth
    again_synth.main()
