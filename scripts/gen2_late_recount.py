"""看得晚、看得抖（Q）：另写的一份重算（docs/gen2/late.md 第 6 节第 9 条和登记）。只用 numpy 和标准库，不导入 cerebel：从 Q、P、N、J 原始的逐步记录重算报表里的每一个数，和报表用的程序各写各的。

    python scripts/gen2_late_recount.py runs/gen2_late      # 打印一个 JSON：{数: {名字: 数}, 支: {…逐局逐支}}；gen2_late.py verify 会叫它，并逐个比
看到的，从真的状态和照公式另造的抖自己拼；账、门、认从看到的、策略原来的命令一步一步重算；拿着没有从手自己的记录数，推到哪儿用转动矩阵另算；喂的变没变，另拼成 float32 再比。记录里写的这些都不看，只有和准的第几步分开，比的是两局记下来的账和喂的。
区间：每次重抽、每一格的分子分母都是整数，通分以后全是整数，排序、插值、判过不过线都不用浮点数。分数写成 [分子, 分母]。
"""
import argparse
import json
import math
from fractions import Fraction as F
from multiprocessing import Pool
from pathlib import Path

import numpy as np

NAMES = ["akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"]      # state_obj_pos 和仿真状态的次序，读的时候核
SPOTS = ["wooden_cabinet_1_top_side", "wooden_cabinet_1_top_region", "wooden_cabinet_1_middle_region", "wooden_cabinet_1_bottom_region", "flat_stove_1_cook_region", "flat_stove_1_default_site", "wine_rack_1_top_region"]
ON = [4, 4, 4, 4, 5, 5, 6]                                          # 每个标记点跟着第几样一起抖
JOB = {1: (0, ("site", 4), (-89.64, -0.62), (-260.24, 210.23)), 2: (2, ("site", 0), (-200.37, -49.06), (25.98, -255.14)), 7: (1, ("obj", 0), (-49.70, 130.59), (-85.62, 1.56)), 9: (0, ("obj", 3), (-90.76, -0.09), (48.57, -19.22))}      # 要抓第几样，目的地，两个老地方（毫米）
WHO = (1, 2, 7, 9)
CELLS = (("here", 1), ("here", 2), ("here", 7), ("here", 9), ("thing", 1), ("thing", 2), ("thing", 7), ("goal", 7), ("goal", 9))
CALM, MOVE = CELLS[:4], CELLS[4:]
GROUPS = {"平时": CALM, "滑开": MOVE, "九格": CELLS}
ARMS = {"low": (2, 2, False), "late2": (2, 0, False), "jitter2": (0, 2, False), "high": (4, 5, False), "late4": (4, 0, False), "jitter5": (0, 5, False), "push4": (4, 0, True)}      # 晚几步，抖几毫米，推不推
TIERS = {"低档": ("low", "late2", "jitter2"), "高档": ("high", "late4", "jitter5")}
AFTER, TAG = {"here": None, "thing": 10, "goal": 0}, {"here": "here", "thing": "grab10", "goal": "carry00"}
FIVE = ("摆不成", "没合过爪", "合了没拿起来", "拿起来没张过爪", "拿起来又张过爪")
KINDS = ("没拿起来", "中途掉了", "放偏了", "别的")
BIG = (("wooden_cabinet_1_", "柜子"), ("wine_rack_1_", "酒架"), ("flat_stove_1_", "炉子"))
TOUCH = ("柜子", "酒架", "炉子", "别的东西")
HELD = {1: (*TOUCH, "桌子"), 9: (*TOUCH, "目的地", "桌子"), 7: ("目的地",), 2: ("别的东西",)}
STOPS = ("滑满了", "合过爪了", "张过爪了", "一直没拿起来", "回合结束了")
SHUTS = ("合过爪", "近了", "张爪", "一拿起来就近")
LINES = {"一": ("lo", -5), "二": ("lo", -5), "三": ("hi", 2), "高一": ("lo", -5), "高二": ("lo", -5), "高三": ("hi", 2), "五": ("lo", 0)}
KEYS = ("success", "at", "close", "lift", "leave", "five", "kind", "fell", "bump", "ever", "pushed", "one", "two", "held", "empty", "run one", "run two", "line", "stall", "said", "true", "sensed", "let", "over", "grab", "carry", "door grab", "door carry", "news", "calm", "ledger", "command", "hand", "part", "part by", "resp", "pieces", "first", "why", "robot", "other", "drift", "push")
STATES = ("obj_pos", "obj_quat", "site_pos", "fixture_qpos", "eef_pos", "eef_quat", "gripper_qpos")
BOOK = ("walk_u", "walk_a", "walk_B", "walk_w", "walk_S", "walk_over")
FED, FULL = ("objects", "sites", "fixture", "proprio", "instruction"), ("fed_hand", "fed_things", "fed_sites")
cell = lambda a, k: f"{a} #{k}"
DOORS = [0.150, 0.100]                                              # 去抓、拿着走的门（米）；假批次会给别的


def load(path):
    with np.load(path) as z:
        m = json.loads(str(z["meta"]))
        if m.get("nowhere"):
            return m, None
        if m["state_objects"] != NAMES or m["state_sites"] != SPOTS:
            raise ValueError("次序变了")
        want = ["action_cmd", "held", "own", "count", "task", "sampled", "contact_bodies", "contact_mask", "cap_bodies", "cap_contact_step", "cap_contact_body", *(f"state_{c}" for c in STATES), "walk_raw", "slide_before", "slide_after", *BOOK, *FULL]
        return m, {c: z[c] for c in want if c in z.files}


def kind_of(body, thing, goal):
    """刚体名 → 哪一样。"""
    for head, word in BIG:
        if body.startswith(head):
            return word
    if body == "table":
        return "桌子"
    if body.endswith("_main") and body[:-5] in NAMES:
        i = NAMES.index(body[:-5])
        return "" if i == thing else "目的地" if i == goal else "别的东西"
    return ""


def rests(r):
    """停滞该在哪几步报：往回看 40 步，手、每样东西的包围盒对角线、每个关节的幅度都不到线。只看真的状态。"""
    H, O, J, T = r["state_eef_pos"].tolist(), r["state_obj_pos"].tolist(), r["state_fixture_qpos"].tolist(), len(r["held"])
    box = lambda P: math.sqrt(sum((max(c) - min(c)) ** 2 for c in zip(*P)))
    out, since = [], 0
    for s in range(1, T + 1):
        if s - since < 40:
            continue
        w = range(s - 40, s + 1)
        if box([H[i] for i in w]) < 0.02 and all(box([O[i][n] for i in w]) < 0.01 for n in range(4)) and all(max(J[i][n] for i in w) - min(J[i][n] for i in w) < 0.01 for n in range(4)):
            out.append(s)
            since = s
    ended = int(r["count"][-1]) >= 10 or int(r["task"][-1]) >= 300
    return [s for s in out if s != T or not ended]


def stuck(r, own, events):
    """沿命令方向进展小，第一次报在第几步；停滞在同一个窗口里第一次报在第几步，events 是几份停滞的步 → (线, [各份])。"""
    c, P, stop, T = r["action_cmd"].tolist(), (r["state_eef_pos"] * 1000).tolist(), (r["held"] > 0).tolist(), len(r["held"])
    shut = next((s for s in range(1, T + 1) if c[s - 1][6] > 0), None)
    end = next((s for s in range(shut, T + 1) if c[s - 1][6] < 0), T + 1) if shut else T + 1
    row, line = 0, None
    push = [[min(1.0, max(-1.0, v)) for v in x[:3]] for x in c]
    for s in range(10, end):                                        # 第 s 步做完，往回看 10 步
        good = not any(stop[s - 10: s])
        if good:
            v = [12 * math.fsum(x[i] for x in push[s - 10: s]) for i in range(3)]
            far = math.sqrt(sum(x * x for x in v))
            good = far >= 15 - 1e-12 and sum((P[s][i] - P[s - 10][i]) * v[i] for i in range(3)) / far < 0.2 * far
        row = row + 1 if good else 0
        if row == 20:
            line = s
            break
    first = own[0] + 1 if own else None
    return None if line and first and first < line else line, [next((s for s in v if s < end and (first is None or s <= first)), None) for v in events]


def longest(hits, a, b):
    """第 a 步以后、第 b 步以前，每一类连着碰最久的一段 [几步, 从, 到]。"""
    out = {}
    for w in TOUCH:
        steps = sorted({s for s, x in hits if x == w and a < s < b})
        runs, i = [], 0
        while i < len(steps):
            j = i
            while j + 1 < len(steps) and steps[j + 1] == steps[j] + 1:
                j += 1
            runs.append([j - i + 1, steps[i], steps[j]])
            i = j + 1
        if runs:
            out[w] = max(runs, key=lambda v: (v[0], -v[1]))
    return out


def book(r, X, Y, H, old):
    """账、换、门、认：一步一步重算，只用普通的数。X、Y：看到的要抓的、目的地，H：手，每一行的位置（三个数）。"""
    raw, grip, wide = r["walk_raw"].astype(float).tolist(), r["action_cmd"][:, 6].tolist(), (r["state_gripper_qpos"][:, 0] - r["state_gripper_qpos"][:, 1]).tolist()
    unit, T = 0.27 * 0.05, len(raw)
    away = lambda p, q: [p[i] - q[i] / 1000 for i in (0, 1)]
    aim, known, door, news, shut = away(X[0], old[0]), X[0][:2], True, [], []
    B, w, S, change, stop, path = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], None, None, [[0.0, 0.0]]
    mine = list(aim)                                                # 喂的时候要抓的减多少；目的地减多少
    aims, cut, give, dest = [list(aim)], [list(mine)], [away(Y[0], old[1])], away(Y[0], old[1])
    for s in range(1, T + 1):
        x = raw[s - 1]
        if change and not stop and x[6] < 0:
            stop = s
        owe, add = [aim[i] - B[i] for i in (0, 1)], [0.0, 0.0]
        if not stop and math.hypot(*owe) > 1e-9:
            u = [v / unit for v in owe]
            size = math.hypot(*u)
            u = [v * min(1.0, 0.4 / size) for v in u]
            base = [min(1.0, max(-1.0, x[i])) for i in (0, 1)]
            add = [min(1.0, max(-1.0, base[i] + u[i])) - base[i] for i in (0, 1)]
        B = [B[i] + unit * add[i] for i in (0, 1)]
        w = [0.6 * w[i] + 0.4 * (unit * add[i]) for i in (0, 1)]
        S = [S[i] + w[i] for i in (0, 1)]
        path.append(S)
        if change:
            mine = [mine[i] + w[i] for i in (0, 1)]
        new = not change and grip[s - 1] > 0 and X[s][2] - X[0][2] > 0.03 and wide[s] >= 0.002
        if new:
            change, aim = s, away(Y[s], old[1])
            dest = list(aim)
        near = math.dist(X[s], Y[s]) < DOORS[1] if change else math.dist(H[s], X[s]) < DOORS[0]
        if new:
            door, known = not near, Y[s][:2]
            if near:
                shut.append(("goal", s, SHUTS[3]))
        else:
            reason = (SHUTS[2] if stop else SHUTS[1] if near else None) if change else SHUTS[0] if grip[s - 1] > 0 else SHUTS[1] if near else None
            if door and reason:
                door = False
                shut.append(("goal" if change else "thing", s, reason))
            spot = (Y if change else X)[s]
            if door and math.dist(spot[:2], known) > 0.001:
                known, aim = spot[:2], away(spot, old[1 if change else 0])
                news.append(("goal" if change else "thing", s))
                if change:
                    dest = list(aim)
                else:
                    mine = list(aim)
        aims.append(list(aim))
        cut.append(list(mine))
        give.append(list(dest))
    return {"changed": change, "over": stop, "S": path, "news": news, "shut": shut, "aims": aims, "cut": cut, "give": give}


def matrix(q):
    """四元数（xyzw）→ 转动矩阵。"""
    x, y, z, w = (q / np.sqrt((q ** 2).sum(-1, keepdims=True))).T
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]).transpose(2, 0, 1)


def pushing(r, seen, spin, late, b, g):
    """随手推 → (哪几行推了, 推到哪儿 [T+1, 3], 每次采样 (推了没有, 喂的变了没有))。"""
    q, grip, on = r["state_gripper_qpos"], r["action_cmd"][:, 6].tolist(), [False]
    w = (q[:, 0] - q[:, 1]).tolist()
    for n in range(1, len(w)):
        on.append(grip[n - 1] > 0 and w[n] >= 0.002 and (on[-1] or abs(w[n] - w[n - 1]) < 0.0005))
    on, H, R = np.array(on) & (late > 0), r["state_eef_pos"], matrix(r["state_eef_quat"])
    s = np.maximum(np.arange(len(on)) - late, 0)
    turn = R @ R[s].transpose(0, 2, 1)
    to = np.where(on[:, None], H + (turn @ (seen - H[s])[..., None])[..., 0], seen)
    M = matrix(spin)
    new = np.where(on[:, None, None], turn @ M, M)
    shot = []
    for i in np.flatnonzero(r["sampled"]).tolist():                 # 第 i + 1 步采样，看第 i − 1、i 行
        two = [max(i - 1, 0), i]
        less = [np.array([*b["cut"][n], 0.0]) for n in two]
        eat = lambda P, Z: [np.float32(np.r_[P[n] - v, Z[n][:, 0], Z[n][:, 1]]) for n, v in zip(two, less)]
        shot.append((bool(on[two].any()), any((x != y).any() for x, y in zip(eat(to, new), eat(seen, M)))))
    return on, to, shot


def one(job):
    """一支。job：(路径, 指令, 场景, 编号, 晚几步, 抖几毫米, 推不推, N 那一局的路径, 准的路径)。"""
    path, k, a, e, late, jitter, push, other, partner = job
    m, r = load(path)
    g, (sort, where), *old = JOB[k]
    goal = where if sort == "obj" else None
    H, O, Q, c, T = r["state_eef_pos"], r["state_obj_pos"], r["state_obj_quat"], r["action_cmd"][:, 6].tolist(), len(r["held"])
    X, Y = O[:, g].tolist(), (O[:, where] if sort == "obj" else r["state_site_pos"][:, where]).tolist()
    # 看到的
    back = [max(n - late, 0) for n in range(T + 1)]
    E = np.random.default_rng([20270901, k, e]).standard_normal((1001, 7, 3))[:T + 1] * (jitter / 1000)
    VO, VS = O[back] + E[:, :4] if jitter else O[back], r["state_site_pos"][back] + E[:, ON] if jitter else r["state_site_pos"][back]
    b = book(r, VO[:, g].tolist(), (VO[:, where] if sort == "obj" else VS[:, where]).tolist(), H.tolist(), old)
    # 真的事件
    high = [p[2] - X[0][2] for p in X]
    shut = next((s for s in range(1, T + 1) if c[s - 1] > 0), None)
    up = next((s for s in range(1, T + 1) if c[s - 1] > 0 and high[s] > 0.03), None)
    leave = up and next((s for s in range(up + 1, T + 1) if c[s - 1] < 0), None)
    wide = (r["state_gripper_qpos"][:, 0] - r["state_gripper_qpos"][:, 1]).tolist()
    true = next((s for s in range(1, T + 1) if c[s - 1] > 0 and high[s] > 0.03 and wide[s] >= 0.002), None)
    let = true and next((s for s in range(true + 1, T + 1) if c[s - 1] < 0), None)
    own = [i for i, v in enumerate(r["own"].tolist()) if v == 1]
    line, (stall, said) = stuck(r, own, [rests(r), [y["step"] for y in m["events"] if y["kind"] == "stalled"]])
    apart = O[:, g] - H
    fell = bool(up) and any(math.dist(apart[s], apart[up]) > 0.08 for s in range(up + 1, leave or T + 1))
    # 碰倒别的
    over = np.zeros(T + 1, bool)
    for i in [i for i in range(4) if i not in (g, goal)]:
        (x0, y0, z0, w0), q = Q[0, i], Q[:, i]
        dx = q[:, 3] * -x0 + q[:, 0] * w0 + q[:, 1] * -z0 - q[:, 2] * -y0      # 后来的朝向 × 起始朝向的逆：绕水平轴转了多少
        dy = q[:, 3] * -y0 + q[:, 1] * w0 + q[:, 2] * -x0 - q[:, 0] * -z0
        over |= (np.sqrt(((O[:, i] - O[0, i]) ** 2).sum(1)) * 1000 >= 20) | (np.degrees(2 * np.arcsin(np.clip(np.hypot(dx, dy), 0, 1))) >= 30)
    # 接触
    body, robot = [str(v) for v in r["cap_bodies"]], ("robot0", "gripper0")
    hits = {(int(s) + 1, kind_of(body[j] if body[i].startswith(robot) else body[i], g, goal)) for s, (i, j) in zip(r["cap_contact_step"], r["cap_contact_body"].tolist()) if body[i].startswith(robot) != body[j].startswith(robot)}
    met = lambda p, q: [w for w in TOUCH if any(p < s < q and x == w for s, x in hits)]
    two = held = None
    if up:
        end, held = leave or T + 1, []
        two = met(up, end)
        for n, name in enumerate(str(v) for v in r["contact_bodies"]):
            if r["contact_mask"][up: end - 1, n].any() and not name.startswith(robot):
                held.append(kind_of(name, g, goal) if g == 0 else ("目的地" if goal == 0 else "别的东西") if name == f"{NAMES[g]}_main" else "")
        held = [w for w in HELD[k] if w in held]
    won, slid = bool(own), 0
    out = {"success": won, "at": own[0] + 1 if own else None, "close": shut, "lift": up, "leave": leave, "five": FIVE[4 if leave else 3 if up else 2 if shut else 1], "kind": None if won else KINDS[0 if not up else 1 if fell else 2 if leave else 3], "fell": fell, "bump": bool(over[-1]), "ever": bool(over.any()), "one": met(0, shut or T + 1), "two": two, "held": held, "empty": bool(up and leave == up + 1), "run one": longest(hits, 0, shut or T + 1), "run two": longest(hits, up, leave or T + 1) if up else None, "line": line, "stall": stall, "said": said, "true": true, "sensed": b["changed"], "let": let, "over": b["over"]}
    # 账：某一步的命令以前那个状态
    real = lambda which, s: [(X if which == "thing" else Y)[s][i] - old[which == "goal"][i] / 1000 for i in (0, 1)]
    mm = lambda p, q: 1000 * math.hypot(p[0] - q[0], p[1] - q[1])

    def gap(which, s):
        if not s:
            return None
        n, known = s - 1, which == "thing" or b["changed"] is not None and b["changed"] <= s - 1
        return [mm(real(which, n), b["S"][n]), mm(real(which, n), b["aims"][n]) if known else None, mm(b["aims"][n], b["S"][n]) if known else None]
    gate = {w: [s, y, mm(real(w, s), b["aims"][s])] for w, s, y in b["shut"]}
    last, calm = {"thing": 0, "goal": b["changed"]}, {"thing": 0, "goal": 0}
    for w, s in b["news"]:
        calm[w] += mm(real(w, back[s]), real(w, back[last[w]])) <= 1.0
        last[w] = s
    stop, mean = gate["thing"][0] if "thing" in gate else T, lambda v: math.fsum(v) / len(v) if v else None
    cmd, P = r["action_cmd"][:, :2].tolist(), H[:, :2].tolist()
    out |= {"grab": gap("thing", shut), "carry": gap("goal", let), "door grab": gate.get("thing"), "door carry": gate.get("goal"), "news": [sum(w == v for w, _ in b["news"]) for v in ("thing", "goal")], "calm": [calm["thing"], calm["goal"]], "ledger": mean([mm(b["S"][s], b["S"][s - 1]) for s in range(1, stop + 1)]), "command": mean([math.dist(cmd[s - 1], cmd[s - 2]) for s in range(2, stop + 1)]), "hand": mean([mm(P[s], P[s - 1]) for s in range(1, stop + 1)])}
    # 和准的第几步分开：账看哪一步先有一个数不同，喂的看哪一次采样先不同
    out |= {"part": None, "part by": None}
    if partner:
        m2, r2 = load(partner)
        n = min(T, len(r2["held"]))
        books = next((s for s in range(1, n + 1) if any(r[v][s - 1].tobytes() != r2[v][s - 1].tobytes() for v in BOOK)), None)
        feeds = next((y["step"] for i, (y, z) in enumerate(zip(m["feeds"], m2["feeds"])) if [y[v] for v in FED] != [z[v] for v in FED] or any(r[v][i].tobytes() != r2[v][i].tobytes() for v in FULL)), None)
        if books or feeds:
            out |= {"part": min(books or T + 1, feeds or T + 1), "part by": "喂的" if feeds and (not books or feeds <= books) else "账"}
    # 响应：第 1～4 份报告新抽的水平抖，手后来第 l 步往那边走了多少（毫米）
    out["resp"] = [[math.fsum(1000 * (P[n + v][i] - P[n + v - 1][i]) * 1000 * E[n, g, i] for n in (1, 2, 3, 4) for i in (0, 1)) for v in range(7)], math.fsum((1000 * E[n, g, i]) ** 2 for n in (1, 2, 3, 4) for i in (0, 1))] if jitter else None
    # 滑
    out |= dict.fromkeys(("pieces", "first", "why", "robot", "other", "drift", "push"))
    piece = [0.0, 0.0]
    if a != "here":
        tries = len(load(other)[0]["placed"]["tries"])
        th = 2 * math.pi * TURN[k, e, int(a == "goal"), tries - 1]
        piece = [0.05 * math.cos(th) / 10, 0.05 * math.sin(th) / 10]
        base = AFTER[a] if a == "thing" else true and true + AFTER[a]
        halt = shut if a == "thing" else let
        at = [] if base is None else [s for s in range(base + 1, base + 11) if s <= min(T, halt or T)]
        slid = len(at)
        col = 10 + 7 * (g if a == "thing" else goal)
        B, A = r["slide_before"][:, col: col + 3].tolist(), r["slide_after"][:, col: col + 3].tolist()
        touch = m["slid"]["hits"]
        out |= {"pieces": slid, "first": at[0] if at else None, "why": STOPS[3] if base is None else STOPS[0] if slid == 10 else STOPS[1 if a == "thing" else 2] if halt else STOPS[4], "robot": any("robot0_base" in h for h in touch), "other": any([x for x in h if x != "robot0_base"] for h in touch), "drift": max([1000 * math.dist(q, p) for p, q in zip(A, B[1:])], default=0.0) if at else None}
    out["pushed"] = None if goal is None else 1000 * math.sqrt(sum((O[-1, goal, i] - O[0, goal, i] - (slid * piece[i] if a == "goal" and i < 2 else 0)) ** 2 for i in range(3)))
    if push and late:
        on, to, shot = pushing(r, VO[:, g], Q[back][:, g], late, b, g)
        rows = range(shut, let or T + 1) if shut else []
        far = lambda W: math.fsum(1000 * math.dist(W[n], O[n, g]) for n in rows)
        hold = sum(bool(on[n]) and 1000 * math.dist(H[n], H[n - 1]) >= 2 and 1000 * math.dist(O[n, g], O[n - 1, g]) < 0.2 for n in range(1, T + 1))
        out["push"] = [int(on.sum()), sum(x for x, _ in shot), sum(y for _, y in shot), len(rows), far(VO[:, g]), far(to), hold]
    return out


def brief(path):
    """外面的参照：做没做成、末帧碰倒别的。"""
    m, r = load(path)
    g, (sort, where), *_ = JOB[m["instr"]]
    O, Q, out = r["state_obj_pos"], r["state_obj_quat"], False
    for i in range(4):
        if i != g and not (sort == "obj" and i == where):
            p, q = matrix(Q[[0, -1], i])
            out |= 1000 * math.dist(O[-1, i], O[0, i]) >= 20 or math.degrees(math.acos(max(-1.0, min(1.0, float((q @ p.T)[2, 2]))))) >= 30      # 竖直的那条轴歪了多少
    return [bool((r["own"] == 1).any()), bool(out)]


def again(job):
    """N 的原位照 P 的规矩重算，会不会重新认。"""
    path, k = job
    m, r = load(path)
    g, (sort, where), *old = JOB[k]
    return bool(book(r, r["state_obj_pos"][:, g].tolist(), (r["state_obj_pos"] if sort == "obj" else r["state_site_pos"])[:, where].tolist(), r["state_eef_pos"].tolist(), old)["news"])


def lost(path):
    with np.load(path) as z:
        return bool(json.loads(str(z["meta"])).get("nowhere"))


TURN = np.random.default_rng(20270401).random((11, 400, 2, 10))      # 挪的方向，登记的公式


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--p", default="runs/gen2_again")
    ap.add_argument("--n-root", default="runs/gen2_walk")
    ap.add_argument("--j", default="runs/gen2_align")
    for n, v in (("starts", 50), ("draws", 10_000), ("n", 400), ("few", 200), ("still", 100)):
        ap.add_argument(f"--{n}", type=int, default=v)
    ap.add_argument("--doors", type=float, nargs=2, default=None)
    z = ap.parse_args()
    if not Path(z.root).is_dir():
        raise SystemExit(f"没有 {z.root}")
    if z.doors:
        DOORS[:] = z.doors
    S, D, N, FEW, out = z.starts, z.draws, z.n, z.few, {}
    n_of = lambda a, k, e: f"{z.n_root}/walk/steps/{a}_walk_i{k:02d}_ep{e:03d}.npz"
    exact = lambda a, k, e: n_of(a, k, e) if a == "here" and e >= z.still else f"{z.p}/{'still' if a == 'here' else 'main'}/steps/{TAG[a]}_again_i{k:02d}_ep{e:03d}.npz"
    cold = lambda a, k, e: f"{z.j}/here/steps/here_now_i{k:02d}_ep{e:03d}.npz" if a == "here" else f"{z.p}/main/steps/{TAG[a]}_walk_i{k:02d}_ep{e:03d}.npz"
    size = {"exact": N, "low": N, **{s: FEW for s in ARMS if s != "low"}}
    with Pool(12) as pool:
        ids = [(a, k, e) for a, k in MOVE for e in range(N)]
        gone = {i for i, no in zip(ids, pool.map(lost, [n_of(*i) for i in ids], 16)) if no}
        jobs = {}
        for a, k in CELLS:
            for s, (late, jitter, push) in {"exact": (0, 0, False), **ARMS}.items():
                for e in range(size[s]):
                    jobs[a, k, s, e] = None if (a, k, e) in gone else (exact(a, k, e) if s == "exact" else f"{z.root}/{'low' if s == 'low' else 'rest'}/steps/{TAG[a]}_{s}_i{k:02d}_ep{e:03d}.npz", k, a, e, late, jitter, push, n_of(a, k, e), None if s == "exact" else exact(a, k, e))
        real = [i for i, v in jobs.items() if v]
        A = dict.fromkeys(jobs) | dict(zip(real, pool.map(one, [jobs[i] for i in real], 8)))
        ids = [(a, k, e) for a, k in CELLS for e in range(N if a == "here" else FEW)]      # J 的现在有 400 个，比的时候只用前 200
        C = dict.fromkeys(ids) | dict(zip([i for i in ids if i not in gone], pool.map(brief, [cold(*i) for i in ids if i not in gone], 8)))
        ids = [(k, e) for k in WHO for e in range(N)]
        out["Q relearn"] = [list(i) for i, no in zip(ids, pool.map(again, [(n_of("here", k, e), k) for k, e in ids], 8)) if no]
    pick = np.random.default_rng(20270902).integers(0, S, (D, 4, S))
    many = np.stack([(pick == s).sum(2) for s in range(S)], 2)      # 每次重抽、每条指令，每个起点抽到几次
    get = lambda a, k, s, e, key: None if (v := C.get((a, k, e)) if s == "cold" else A.get((a, k, s, e))) is None else int(v[key == "bump"] if s == "cold" else v[key])
    group = lambda a, k, s, n=None: [v for e in range(min(size[s], n or N)) for v in [A[a, k, s, e]] if v is not None]
    half = lambda v: float(np.median(v)) if len(v) else None
    nine = lambda v: float(np.quantile(v, 0.9)) if len(v) else None

    def put(head, **kw):
        out.update({f"{head} {n}": v for n, v in kw.items()})

    # ================================================================ 区间
    def cut(v, p):
        """排好序的整数，第 p × (个数 − 1) 个，线性插值。"""
        at = p * (len(v) - 1)
        i = at.numerator // at.denominator
        return v[i] + (at - i) * (v[min(i + 1, len(v) - 1)] - v[i])

    def spread(cells):
        """[(指令, [(起点, 差)])] → (差, 下, 上, 有的格一对都没抽到的几次)，百分点，精确分数。"""
        if any(not g for _, g in cells):
            return None, None, None, 0
        tops, lows = [], []
        for k, g in cells:
            a, b = np.zeros(S, np.int64), np.zeros(S, np.int64)
            for s, d in g:
                a[s] += d
                b[s] += 1
            w = many[:, WHO.index(k)]
            tops.append((w @ a).tolist())
            lows.append((w @ b).tolist())
        diff = sum(F(sum(d for _, d in g), len(g)) for _, g in cells) * 100 / len(cells)
        empty = sum(any(v[i] == 0 for v in lows) for i in range(D))
        if empty:
            return diff, None, None, empty
        base = math.lcm(*{n for v in lows for n in v})              # 通分：每一格的分母都整除它
        rows = sorted(sum(t[i] * (base // n[i]) for t, n in zip(tops, lows)) for i in range(D))
        return diff, *(F(cut(rows, p)) * 100 / (base * len(cells)) for p in (F(1, 40), F(39, 40))), 0

    def sign(g):
        """按起点整簇翻符号：总和落在每个数上的有几种，摊在一条线上数。"""
        by = [0] * S
        for s, d in g:
            by[s] += d
        size, live = sum(map(abs, by)), [d for d in by if d]
        ways = [0] * (2 * size + 1)
        ways[size] = 1
        for d in live:
            ways = [(ways[i - d] if 0 <= i - d <= 2 * size else 0) + (ways[i + d] if 0 <= i + d <= 2 * size else 0) for i in range(2 * size + 1)]
        return F(sum(n for i, n in enumerate(ways) if abs(i - size) >= abs(sum(by))), 2 ** len(live))

    def contrast(name, cells, first, second, key="success", most=None):
        rows, tally, base = [], [0] * 5, f"Q tests {name}"
        for a, k in cells:
            g = [(e % S, p, q) for e in range(min(N, most or N)) for p, q in [(get(a, k, first, e, key), get(a, k, second, e, key))] if p is not None and q is not None]
            d = [(s, p - q) for s, p, q in g]
            up, down = sum(p > q for _, p, q in g), sum(p < q for _, p, q in g)
            row, n = [len(g), sum(p for _, p, _ in g), sum(q for *_, q in g), down, up], up + down
            tally = [p + q for p, q in zip(tally, row)]
            put(f"{base} each {cell(a, k)}", **dict(zip(("n", "a", "b", "lost", "won"), row)), **dict(zip(("diff", "lo", "hi", "empty"), spread([(k, d)]))), p=min(1.0, 2 * sum(math.comb(n, i) for i in range(min(up, down) + 1)) / 2 ** n) if n else 1.0, flip=sign(d))
            rows.append((k, d))
        v = dict(zip(("diff", "lo", "hi", "empty"), spread(rows)))
        put(base, **dict(zip(("n", "a", "b", "lost", "won"), tally)), **v)
        return v
    T = {i: contrast(i, g, "low", "exact", key) for i, g, key in (("一", CALM, "success"), ("二", MOVE, "success"), ("三", CELLS, "bump"))}
    T |= {i: contrast(i, g, "high", "exact", key, FEW) for i, g, key in (("高一", CALM, "success"), ("高二", MOVE, "success"), ("高三", CELLS, "bump"))}
    T["五"] = contrast("五", CELLS, "push4", "late4", most=FEW)
    for s in ARMS:
        T |= {(s, w): contrast(f"{s} {w}", g, s, "exact", most=FEW) for w, g in GROUPS.items()}
        contrast(f"{s} 碰倒", CELLS, s, "exact", "bump", FEW)
    contrast("外面 滑开", MOVE, "high", "cold", most=FEW)
    contrast("外面 原位", CALM, "high", "cold", most=FEW)
    for t, (both, late, shake) in TIERS.items():                    # 交互：合起来 − 只晚 − 只抖 + 准
        for w, g, key in (*((w, g, "success") for w, g in GROUPS.items()), ("碰倒", CELLS, "bump")):
            rows = []
            for a, k in g:
                v = [(e % S, [get(a, k, s, e, key) for s in (both, late, shake, "exact")]) for e in range(FEW)]
                rows.append((k, [(s, x[0] + x[3] - x[1] - x[2]) for s, x in v if None not in x]))
                out[f"Q cross {t} {w} each {cell(a, k)}"] = F(100 * sum(d for _, d in rows[-1][1]), len(rows[-1][1])) if rows[-1][1] else None
            put(f"Q cross {t} {w}", n=sum(len(v) for _, v in rows), **dict(zip(("diff", "lo", "hi", "empty"), spread(rows))))
    ok = {i: T[i][end] is not None and (T[i][end] < line if end == "hi" else T[i][end] > line) for i, (end, line) in LINES.items()}
    out.update({f"Q ok {i}": bool(v) for i, v in ok.items()} | {"Q main": ok["一"] and ok["二"] and ok["三"], "Q high": ok["高一"] and ok["高二"] and ok["高三"]})

    # ================================================================ 每一格
    for a, k in CELLS:
        c = cell(a, k)
        for s in ("exact", *ARMS):
            for part, n in (("", None), (" 前", FEW)):
                g = group(a, k, s, n)
                put(f"Q won {c} {s}{part}", n=len(g), won=sum(x["success"] for x in g), at=half([x["at"] for x in g if x["success"]]))
            g, h, late = group(a, k, s), f"Q cells {c} {s}", ARMS[s][0] if s in ARMS else 0
            put(h, n=len(g), lifted=sum(bool(x["lift"]) for x in g), fell=sum(x["fell"] for x in g), bump=sum(x["bump"] for x in g), ever=sum(x["ever"] for x in g), back=sum(x["ever"] and not x["bump"] for x in g))
            for i, which in enumerate(("grab", "carry")):
                v, d = [x[which] for x in g if x[which]], [x[f"door {which}"] for x in g if x[f"door {which}"]]
                split = [x for x in v if x[1] is not None]
                out.update({f"{h} {which} n": len(v), f"{h} {which} mid": half([x[0] for x in v]), f"{h} {which} nine": nine([x[0] for x in v]), f"{h} {which} far": sum(x[0] > 10 for x in v), f"{h} {which} unsplit": len(v) - len(split), f"{h} {which} miss mid": half([x[1] for x in split]), f"{h} {which} miss nine": nine([x[1] for x in split]), f"{h} {which} owe mid": half([x[2] for x in split]), f"{h} {which} owe nine": nine([x[2] for x in split])})
                out.update({f"{h} {which} door": len(d), f"{h} {which} door at": half([x[0] for x in d]), f"{h} {which} leak mid": half([x[2] for x in d]), f"{h} {which} leak nine": nine([x[2] for x in d])} | {f"{h} {which} door {w}": sum(x[1] == w for x in d) for w in SHUTS})
                out.update({f"{h} {which} news": half([x["news"][i] for x in g]), f"{h} {which} calm": half([x["calm"][i] for x in g]), f"{h} {which} calm max": max([x["calm"][i] for x in g], default=None)})
            put(h, **{w: half([x[w] for x in g if x[w] is not None]) for w in ("ledger", "command", "hand")})
            pairs = [(x["true"], x["sensed"], x["let"]) for x in g]
            d = [q - p for p, q, _ in pairs if p and q]
            put(h, 都有=len(d), 只有真的=sum(bool(p) and not q for p, q, _ in pairs), 只有看到的=sum(bool(q) and not p for p, q, _ in pairs), 都没有=sum(not p and not q for p, q, _ in pairs))
            out.update({f"{h} gap same": sum(v == late for v in d), f"{h} gap less": sum(v < late for v in d), f"{h} gap more": sum(v > late for v in d), f"{h} gap max": max(d, default=None), f"{h} gap min": min(d, default=None), f"{h} let first": sum(bool(p and q and w and w < q) for p, q, w in pairs)})
            if a != "here":
                drift = [x["drift"] for x in g if x["drift"] is not None]
                out.update({f"{h} why {w}": sum(x["why"] == w for x in g) for w in STOPS})
                put(h, slid=sum(x["pieces"] > 0 for x in g), robot=sum(x["robot"] for x in g), other=sum(x["other"] for x in g), drift=max(drift, default=None))
            if s != "exact":
                v = [x["part"] for x in g if x["part"]]
                out.update({f"{h} part none": len(g) - len(v), f"{h} part mid": half(v), f"{h} part min": min(v, default=None), f"{h} part fed": sum(x["part by"] == "喂的" for x in g), f"{h} part book": sum(x["part by"] == "账" for x in g)})
            out.update({f"{h} one {w}": sum(w in x["one"] for x in g) for w in TOUCH} | {f"{h} two {w}": sum(bool(x["lift"]) and w in x["two"] for x in g) for w in TOUCH})
            for w in ("line", "stall", "said"):
                put(h, **{w: sum(x[w] is not None for x in g), f"{w} won": sum(x[w] is not None and x["success"] for x in g)})
            v = [x["pushed"] for x in g if x["pushed"] is not None]
            out.update({f"{h} pushed": len(v), f"{h} pushed mid": half(v), f"{h} pushed far": sum(x >= 20 for x in v)} | {f"{h} kind {w}": sum(x["kind"] == w for x in g) for w in KINDS} | {f"{h} five {w}": sum(x["five"] == w for x in g) for w in FIVE[1:]} | {f"{h} five 摆不成": size[s] - len(g)})
    # 响应
    for s, (_, jitter, _) in ARMS.items():
        if jitter:
            each = []
            for a, k in CELLS:
                v = [x["resp"] for x in group(a, k, s)]
                each.append([math.fsum(x[0][i] for x in v) / math.fsum(x[1] for x in v) for i in range(7)] if v else None)
                out[f"Q resp {s} {cell(a, k)}"] = each[-1]
            out[f"Q resp {s} 九格"] = [math.fsum(v[i] for v in each) / 9 for i in range(7)] if all(each) else None
    # 推的那支
    for w, cells in (*((cell(*c), [c]) for c in CELLS), ("九格", CELLS)):
        g = [x for c in cells for x in group(*c, "push4")]
        tot = [sum(x["push"][i] for x in g) for i in range(7)]
        put(f"Q push {w}", n=len(g), steps=tot[0], fed=tot[1], changed=tot[2], still=tot[6], **{"still n": sum(x["push"][6] > 0 for x in g)})
        for say, v in (("拿起来过", [x["push"] for x in g if x["true"]]), ("没拿起来过", [x["push"] for x in g if not x["true"]])):
            n = sum(x[3] for x in v)
            put(f"Q push {w}", **{f"{say} n": len(v), f"{say} rows": n, f"{say} seen": math.fsum(x[4] for x in v) / n if n else None, f"{say} fwd": math.fsum(x[5] for x in v) / n if n else None})
    # 路上碰着什么；连着碰得最久的
    for s, n in (("low", N), ("high", FEW)):
        for a, k in CELLS:
            G = [(e, A[a, k, s, e], A[a, k, "exact", e]) for e in range(n) if A[a, k, s, e] and A[a, k, "exact", e]]
            up, h = [(x, y) for _, x, y in G if x["lift"] and y["lift"]], f"Q road {s} {cell(a, k)}"
            put(f"{h} 第一段", n=len(G))
            put(f"{h} 第二段", n=len(up), 空的=[sum(x["empty"] for x, _ in up), sum(y["empty"] for _, y in up)], 只有更新拿起来过=sum(bool(x["lift"]) and not y["lift"] for _, x, y in G), 只有另一支拿起来过=sum(not x["lift"] and bool(y["lift"]) for _, x, y in G), 都没拿起来过=sum(not x["lift"] and not y["lift"] for _, x, y in G))
            put(f"{h} 手里的", n=len(up))
            for part, g, key, kinds in (("第一段", [v[1:] for v in G], "one", TOUCH), ("第二段", up, "two", TOUCH), ("手里的", up, "held", HELD[k])):
                for w in kinds:
                    v = [(w in x[key], w in y[key]) for x, y in g]
                    put(f"{h} {part} {w}", both=v.count((True, True)), more=v.count((True, False)), less=v.count((False, True)))
            found = [(e, part, w, x[key][w], y[key][w], x["success"], y["success"]) for e, x, y in G for part, key in (("第一段", "run one"), ("第二段", "run two")) for w in TOUCH if x[key] and y[key] and w in x[key] and w in y[key]]
            found.sort(key=lambda v: (-max(v[3][0], v[4][0]), v[0], v[1], TOUCH.index(v[2])))
            out[f"Q long {s} {cell(a, k)}"] = [[e, part, w, "一样长" if p[0] == q[0] else "更新" if p[0] > q[0] else "另一支", p, q, t, u] for e, part, w, p, q, t, u in found[:3]]

    # ================================================================ 预测
    def say(flag, value, lo, hi):
        return "不可判" if value is None else "成立" if flag and F(lo) <= value <= F(hi) else "不成立"
    d = {**{i: T[i]["diff"] for i in LINES}, "高": T["high", "九格"]["diff"], "抖": T["jitter5", "九格"]["diff"], "晚": T["late4", "九格"]["diff"]}
    judge = {"Claude": (("-2.5", "1"), ("-3", "1"), ("-1", "1.5"), ("-5", "-1"), ("-1", "2.5"), ("-3", "0.5"), ("-3.5", "0.5")), "Astra": (("-2.5", "0.5"), ("-3.5", "0"), ("-0.6", "1.3"), ("-7", "-2"), ("-1.5", "2"), ("-5", "-1"), ("-3", "0.5"))}
    flag = (ok["一"], ok["二"], ok["三"], not out["Q high"], not ok["五"], True, True)
    for who, v in judge.items():
        out.update({f"预测 {who} {n + 1}": say(f, d[i], *ends) for n, (i, f, ends) in enumerate(zip(("一", "二", "三", "高", "五", "抖", "晚"), flag, v))})
    word = lambda v: [v.numerator, v.denominator] if isinstance(v, F) else [word(x) for x in v] if isinstance(v, (list, tuple)) else v
    arms = {f"{a}_{s} #{k} {e}": None if v is None else [v[c] for c in KEYS] for (a, k, s, e), v in A.items()} | {f"{a}_cold #{k} {e}": v for (a, k, e), v in C.items()}
    print(json.dumps({"数": {n: word(v) for n, v in out.items()}, "支": arms}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
