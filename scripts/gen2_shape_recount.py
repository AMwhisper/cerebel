"""认整个形状（X）的另一份复算：只用 numpy 和标准库，不导入 cerebel，不看报表那边和 perception/shape.py 怎么写。

    python scripts/gen2_shape_recount.py runs/gen2_shape [--jobs 14] [--only 清单.json]

从存下的原始东西（没收过的圈、圈里的深度、存在分数、找到没有、标定，真跑的状态和策略给的命令，裁判读的）逐步重算：
  新看图：模板、每一张的对、五种状态、什么时候找、到手步；旧看图：照 W 的规矩，新鲜、脚印、六种状态；
  每步手上是哪一份、换进去的位置；规则乙的区域、成立、计数；P 的门、认、三本账、喂给模型的水平位置、实发的命令，停住的 20 步；报在第几步、报什么；
再数出放成、说对、六条判据和报表里的数。状态、整数、真假要完全一样；对出来的位置差不到 0.001 毫米；手上的数以后的从存下的报告重算，位置差不到 1e-6 毫米，命令、账差不到 1e-9。→ 标准输出一份 JSON。
对形状换一种算法：朝向用周围各点的奇异值分解，每一轮把阻尼当成另外六行，用最小二乘解。
"""
import argparse
import json
import math
from collections import Counter
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SIZE, NEED, SHARE, GAP = 512, 200, 0.8, 10                          # 眼睛：图多大，至少几个点，见过最大的几成，两只钟
CELL, SAME = 0.002, 0.95                                            # W 的脚印：一格几米，至少几成
HIGH = 0.9023145976636141                                           # 老地方的高度；朝向从记录里读不到，由摘要那一条核
OLD_BOWL, OLD_PLATE = (-90.76 / 1000, -0.09 / 1000), (48.57 / 1000, -19.22 / 1000)      # N 的两个水平老地方
ONE, KEEP, GET, PUSH = 0.27 * 0.05, 0.6, 0.4, 0.4                   # 命令 1 手最后多走几米；每步留几成、走掉几成；最多多发多少
NAMES = {"here": "原位", "moved": "开局就挪", "slide": "拿起才滑", "truth": "真值", "shape": "新看图", "see": "旧看图"}
KIND, OLD_KIND = ("对上了", "没找到", "不在了", "点太少", "没对上"), ("新鲜", "没找到", "不在了", "点太少", "对不上", "相容")
WRONG = ("误停", "没放成", "没报", "报早了", "停住以后又不成立了", "手还碰着")
CELLS = ("here", "moved", "slide")
TINY = 1e-9


def todo():
    out = [("main", c, w, e) for c in CELLS for w in ("truth", "shape") for e in range(400, 600)] + [("main", "slide", "see", e) for e in range(400, 600)]
    out += [("gone", "here", "shape", e) for e in range(400, 440)] + [("none", "here", "shape", e) for e in range(400, 410)] + [("time", "here", "shape", e) for e in range(400, 410)]
    return out + [("check", c, "fed", e) for c in CELLS for e in range(400, 410)] + [("old", c, "truth", e) for c in CELLS for e in range(200, 210)]


# ======================================================================
# 圈、点；旧看图照 W
# ======================================================================
def spread3(m, need):
    """3×3 里至少 need 个：9 = 腐蚀，1 = 膨胀；图外当没有。"""
    a = np.pad(m.astype(np.int8), 1)
    s = sum(a[1 + i:a.shape[0] - 1 + i, 1 + j:a.shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1))
    return s >= need


def cloud(ring, deep, cam):
    """收过 1 像素的圈 → 三维点 [N, 3]，和各点沿前方的深度。"""
    keep = spread3(ring, 9)
    d = deep[keep[ring]].astype(np.float64)
    v, u = np.nonzero(keep)
    pos, mat, fovy = cam
    f = (SIZE / 2) / math.tan(math.radians(fovy) / 2)
    x, y = (u + 0.5 - SIZE / 2) / f * d, (SIZE / 2 - v - 0.5) / f * d
    return np.stack([pos[k] + mat[k, 0] * x + mat[k, 1] * y - mat[k, 2] * d for k in range(3)], 1), d, f


def footprint(p):
    """占了的格子，闭一次再膨胀两次 → (图, 左下角的格号)。四边多留六格，免得碰边。"""
    k = np.floor(p[:, :2] / CELL).astype(int)
    lo = k.min(0) - 6
    m = np.zeros(k.max(0) - lo + 7, bool)
    m[k[:, 0] - lo[0], k[:, 1] - lo[1]] = True
    return spread3(spread3(spread3(spread3(m, 1), 9), 1), 1), lo


def inside(p, print_):
    m, lo = print_
    k = np.floor(p[:, :2] / CELL).astype(int) - lo
    hits = sum(0 <= a < m.shape[0] and 0 <= b < m.shape[1] and bool(m[a, b]) for a, b in k.tolist())
    return hits / len(k)


def eyes_old(z):
    """旧看图：照 W 的规矩逐张重算（新鲜、脚印、重找的钟）→ 各列。"""
    T, cam = len(z["eye_ring"]), (z["cam_pos"], z["cam_mat"], float(z["cam_fovy"]))
    cut = np.r_[0, np.cumsum(z["eye_inside_n"])]
    have, top, top_at, fresh, asked, hold, base, print_, t = False, 0.0, -1, -1, -1, [math.nan] * 3, None, None, 0
    rows = []
    for k in range(T):
        ask = k == 0 or (fresh == -1 or k - fresh >= GAP) and k - asked >= GAP
        asked = k if ask else asked
        got = ask and bool(np.isfinite(z["eye_box"][k]).all())
        have = have or got
        ring = np.unpackbits(z["eye_ring"][k]).reshape(SIZE, SIZE).astype(bool)
        p, d, f = cloud(ring, np.resize(z["eye_inside"][cut[k]:cut[k + 1]], ring.sum()), cam)
        area, n, s = float(np.square(d).sum() / f / f), len(d), float(z["eye_score"][k])
        there = have and s > 0
        if there and n >= NEED and area > top:
            top, top_at = area, k
        why = 1 if not have else 2 if not there else 3 if n < NEED else 4 if area < SHARE * top else 0
        share = math.nan
        if why == 0:
            fresh, hold, base, print_ = k, p.mean(0).tolist(), p, None
        kind = why
        if why == 4:
            print_ = print_ or footprint(base)
            share = inside(p, print_)
            kind = 5 if share >= SAME else 4
        t = 0 if k == 0 else max(t, 50 * k) + (140 if ask else 20)
        rows.append((k, ask, got, n, area, top, top_at, why, fresh, hold, kind, share, math.ceil(t / 50), int(ring.sum())))
    names = ("n", "looked", "found", "count", "area", "big", "big_of", "why", "of", "pos", "kind", "share", "a", "inside_n")
    return {a: np.array(b) for a, b in zip(names, zip(*rows))} | {"fresh": np.array([r[7] == 0 for r in rows])}


# ======================================================================
# 新看图：模板、对、五种状态、重找的钟
# ======================================================================
def spin(r):
    """转动向量 → 旋转矩阵，走四元数。"""
    a = math.sqrt(sum(v * v for v in r))
    s = 0.5 if a < 1e-9 else math.sin(a / 2) / a
    x, y, z, w = r[0] * s, r[1] * s, r[2] * s, math.cos(a / 2)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mould(ring, deep, cam):
    """第 0 张 → 模板：{o 毫米, 每个点（毫米）, 朝向（没有的是空值）, 像素 → 第几个点（没有的是 −1）}。"""
    p, _, f = cloud(ring, deep, cam)
    p = 1000 * p
    v, u = np.nonzero(spread3(ring, 9))
    at = np.full((SIZE + 4, SIZE + 4), -1)
    at[v + 2, u + 2] = np.arange(len(p))
    near = np.stack([at[v + 2 + i, u + 2 + j] for i in range(-2, 3) for j in range(-2, 3)], 1)
    here = near >= 0
    many = here.sum(1)
    q = np.where(here[..., None], p[near], 0.0)
    q = np.where(here[..., None], q - (q.sum(1) / many[:, None])[:, None], 0.0)
    way = np.linalg.svd(q, full_matrices=False)[2][:, 2]
    back = np.einsum("ij,ij->i", way, 1000 * cam[0] - p) < 0
    way = np.where(back[:, None], -way, way)
    way[many < 6] = np.nan
    return {"o": p.mean(0), "p": p, "way": way, "at": at[2:-2, 2:-2], "f": f}


def touch(m, p, t, R, cam):
    """现在的点 → (搬回去以后离 o, 差，没有对应的是空值, 朝向)。"""
    x = np.einsum("ji,nj->ni", R, p - m["o"] - t)
    c = np.einsum("ji,nj->ni", cam[1], x + m["o"] - 1000 * cam[0])
    e, way = np.full(len(p), np.nan), np.full((len(p), 3), np.nan)
    ahead = np.flatnonzero(c[:, 2] < 0)
    z = -c[ahead, 2]
    u, v = np.floor(SIZE / 2 + m["f"] * c[ahead, 0] / z), np.floor(SIZE / 2 - m["f"] * c[ahead, 1] / z)
    seen = (u >= 0) & (u < SIZE) & (v >= 0) & (v < SIZE)
    ahead, k = ahead[seen], m["at"][v[seen].astype(int), u[seen].astype(int)]
    ahead, k = ahead[k >= 0], k[k >= 0]
    d = x[ahead] + m["o"] - m["p"][k]
    good = (np.einsum("ij,ij->i", d, d) < 100) & ~np.isnan(m["way"][k, 0])
    ahead, k, d = ahead[good], k[good], d[good]
    e[ahead], way[ahead] = np.einsum("ij,ij->i", d, m["way"][k]), m["way"][k]
    return x, e, way


def settle(m, p, t, R, cam):
    """→ (t, R, 对得上几成, 解了几轮)。"""
    done = 0
    while done < 25:
        x, e, way = touch(m, p, t, R, cam)
        k = np.flatnonzero(~np.isnan(e))
        if len(k) < 30:
            break
        s = 6.0 if done < 8 else 3.0
        w = np.clip(1 - (e[k] / s) ** 2, 0, None)                   # 权的平方根
        arm = np.stack([x[k, 1] * way[k, 2] - x[k, 2] * way[k, 1], x[k, 2] * way[k, 0] - x[k, 0] * way[k, 2], x[k, 0] * way[k, 1] - x[k, 1] * way[k, 0]], 1)
        A = np.r_[np.c_[way[k], arm] * w[:, None], np.diag(np.sqrt([0.001] * 3 + [30000.0] * 3))]
        h = np.linalg.lstsq(A, np.r_[-w * e[k], np.zeros(6)], rcond=None)[0]
        a = math.sqrt(float(h[3:] @ h[3:]))
        h = h * min(1.0, 0.15 / a) if a else h
        far = math.sqrt(float(h[:3] @ h[:3]))
        step = h[:3] * min(1.0, 8.0 / far) if far else h[:3]
        R = R @ spin(h[3:]).T
        t = t - R @ step
        done += 1
        if min(far, 8.0) < 0.02 and min(a, 0.15) < 0.0002:
            break
    e = touch(m, p, t, R, cam)[1]
    return t, R, int((np.abs(e[~np.isnan(e)]) < 2).sum()) / len(p), done


def eyes_new(z):
    """新看图：从第 0 张起逐张重算 → 各列。"""
    T, cam, none = len(z["eye_ring"]), (z["cam_pos"], z["cam_mat"], float(z["cam_fovy"])), [math.nan] * 3
    cut = np.r_[0, np.cumsum(z["eye_inside_n"])]
    have, top, top_at, well, asked, m, t, R, clock = False, 0.0, -1, -1, -1, None, np.zeros(3), np.eye(3), 0
    rows = []
    for k in range(T):
        ask = (well < 0 or k - well >= GAP) and (asked < 0 or k - asked >= GAP)
        asked = k if ask else asked
        got = ask and bool(np.isfinite(z["eye_box"][k]).all())
        have = have or got
        ring = np.unpackbits(z["eye_ring"][k]).reshape(SIZE, SIZE).astype(bool)
        deep = np.resize(z["eye_inside"][cut[k]:cut[k + 1]], ring.sum())
        p, d, f = cloud(ring, deep, cam)
        area, n, s = float(np.square(d).sum() / f / f), len(d), float(z["eye_score"][k])
        if have and s > 0 and n >= NEED and area > top:
            top, top_at = area, k
        kind = 1 if not have else 2 if not s > 0 else 3 if n < NEED else 4
        fit, move, turn, used, laps, over, both = math.nan, none, [none] * 3, 0, [0, 0], False, [math.nan] * 2
        if kind == 4 and k == 0:
            m, kind = mould(ring, deep, cam), 0
            move, turn = t.tolist(), R.tolist()
        elif kind == 4 and m is not None:
            q = 1000 * p[::math.ceil(n / 800)]
            a = settle(m, q, t, R, cam)
            over = a[2] < 0.6 and area >= SHARE * top
            b = settle(m, q, q.mean(0) - m["o"], np.eye(3), cam) if over else None
            best = b if over and b[2] > a[2] else a
            fit, move, turn, used, laps, both = best[2], best[0].tolist(), best[1].tolist(), len(q), [a[3], b[3] if over else 0], [a[2], b[2] if over else math.nan]
            if best[2] >= 0.6:
                kind, t, R = 0, best[0], best[1]
        well = k if kind == 0 else well
        clock = 0 if k == 0 else max(clock, 50 * k) + (140 if ask else 20)
        rows.append((k, ask, got, n, area, top, top_at, kind, kind, well, ((m["o"] + t) / 1000).tolist() if m else none, math.ceil(clock / 50), int(ring.sum()), kind == 0, fit, move, turn, used, laps, over, both))
    names = ("n", "looked", "found", "count", "area", "big", "big_of", "why", "kind", "of", "pos", "a", "inside_n", "fresh", "fit", "move", "turn", "used", "rounds", "again", "both")
    return {a: np.array(b) for a, b in zip(names, zip(*rows))}


def eyes_differ(z, m, new):
    """→ [哪一栏不同]。新看图：位置、平移差不到 0.001 毫米，旋转、几成差不到 1e-6；旧看图照 W：1e-6 毫米。"""
    whole = ("n", "looked", "found", "count", "big_of", "why", "of", "fresh", "kind", "a", "inside_n") + (("used", "rounds", "again") if new else ())
    bad = [f"eye_{k}" for k in whole if f"eye_{k}" not in z or not np.array_equal(z[f"eye_{k}"].astype(np.int64), m[k].astype(np.int64))]
    near = (("pos", 1e3, 1e-3), ("area", 1e6, 1e-6), ("big", 1e6, 1e-6), ("move", 1.0, 1e-3), ("turn", 1.0, 1e-6), ("fit", 1.0, 1e-6), ("both", 1.0, 1e-6)) if new else (("pos", 1e3, 1e-6), ("area", 1e6, 1e-6), ("big", 1e6, 1e-6), ("share", 1.0, 1e-6))
    for k, unit, tol in near:
        if f"eye_{k}" not in z:
            bad.append(f"没有 eye_{k}")
            continue
        a, b = z[f"eye_{k}"] * unit, m[k].astype(float) * unit
        bad += [] if np.array_equal(np.isnan(a), np.isnan(b)) and (np.abs(a - b)[~np.isnan(a)] < tol).all() else [f"eye_{k}"]
    return bad


# ======================================================================
# 手上的数、规则乙、P 的账
# ======================================================================
def quat_turn(q0, q):
    """从 q 转到 q0 的转动向量（xyzw）。"""
    x, y, z, w = q0
    a, b, c, d = -q[0], -q[1], -q[2], q[3]
    v = np.array([w * a + x * d + y * c - z * b, w * b - x * c + y * d + z * a, w * c + x * b - y * a + z * d])
    s = w * d - x * a - y * b - z * c
    size = float(np.linalg.norm(v))
    if size < 1e-15:
        return np.zeros(3)
    angle = 2 * math.atan2(size, abs(s)) * (1 if s >= 0 else -1)
    return v / size * angle


def cap(v, most):
    n = float(np.linalg.norm(v))
    return v if n <= most else v * most / n


def walk(z, arm, m):
    """真跑的一局照规矩推一遍。m：重算的眼睛（盘子听眼睛的才用）。→ (推出来的各列, 报的是什么、第几步, 拿起来在第几步)。"""
    X, H, W, raw, sent = z["state_obj_pos"], z["state_eef_pos"], z["state_gripper_qpos"], z["walk_raw"], z["action_cmd"]
    by_eye, most, last = arm in ("see", "shape"), len(X) - 1, len(raw)
    old_b, old_p = np.array(OLD_BOWL), np.array(OLD_PLATE)
    if by_eye:
        a, p, first = m["a"].tolist(), m["pos"], m["pos"][0]
        ks, k = [], 0
        for n in range(len(a)):
            while k + 1 < len(a) and a[k + 1] <= n:
                k += 1
            ks.append(k)
        plate = np.array([[p[k][0], p[k][1], HIGH + (p[k][2] - first[2])] for k in ks])
    else:
        ks, plate = None, X[:, 3]
    bowl = X[:, 0]
    near = lambda n: bool(math.sqrt((bowl[n][0] - plate[n][0]) ** 2 + (bowl[n][1] - plate[n][1]) ** 2) < 0.03 and bowl[n][2] >= plate[n][2])
    I, C, count = [near(0)], [False], [0]
    B, w, S, o, d1 = np.zeros(2), np.zeros(2), np.zeros(2), bowl[0][:2] - old_b, bowl[0][:2] - old_b
    aim, away, changed, over = d1, plate[0][:2] - old_p, None, None
    seen, door, marks, goals = bowl[0][:2], True, [(S, o)] * 2, [away] * 2
    out = {c: [] for c in ("u", "a", "B", "w", "S", "over", "open", "new", "seen", "aim", "goal", "fed", "cmd")}
    opened, event, n = False, None, 0
    while event is None and n < last:
        n += 1
        if n % 8 == 1:                                              # 每 8 步叫一次模型：看以前两步，各减自己那时的账
            pair = (max(n - 2, 0), n - 1)
            out["fed"].append([[*(H[t][:2] - s_), *(bowl[t][:2] - o_), *(plate[t][:2] - g_)] for t, (s_, o_), g_ in zip(pair, marks, goals)])
        r = raw[n - 1]
        if changed is not None and over is None and r[6] < 0:
            over = n
        owe, u, add = aim - B, np.zeros(2), np.zeros(2)
        full = r.astype(np.float64)
        if over is None and math.hypot(*owe) > TINY:
            u = owe / ONE
            size = math.hypot(*u)
            u = u * (PUSH / size) if size > PUSH else u
            low = np.clip(full[:2], -1, 1)
            top = np.clip(low + u, -1, 1)
            add, full = top - low, np.r_[top, full[2:]]
        out["cmd"].append(full)
        grip = float(full[6])
        opened = opened or changed is not None and grip < 0
        B, w = B + ONE * add, KEEP * w + GET * ONE * add
        S, was, fresh = S + w, changed, False
        if changed is not None:
            o = o + w
        elif grip > 0 and bowl[n][2] - bowl[0][2] > 0.03 and W[n][0] - W[n][1] >= 0.002:
            changed, away = n, plate[n][:2] - old_p
            aim = away
        # P：每一步看门、看动没动
        if changed is None:
            door = door and not (grip > 0 or np.linalg.norm(H[n] - bowl[n]) < 0.15)
            if door and math.hypot(*(bowl[n][:2] - seen)) > 0.001:
                o = bowl[n][:2] - old_b
                seen, aim, fresh = bowl[n][:2], o, True
        elif was is None:
            seen, door, goals = plate[n][:2], not (over is not None or np.linalg.norm(bowl[n] - plate[n]) < 0.1), [away]
        else:
            door = door and not (over is not None or np.linalg.norm(bowl[n] - plate[n]) < 0.1)
            if door and math.hypot(*(plate[n][:2] - seen)) > 0.001:
                away = plate[n][:2] - old_p
                seen, aim, fresh = plate[n][:2], away, True
        marks, goals = [marks[-1], (S, o)], [goals[-1], away]
        for c, v in (("u", u), ("a", add), ("B", B), ("w", w), ("S", S), ("over", over is not None), ("open", door), ("new", fresh), ("seen", seen), ("aim", aim), ("goal", away)):
            out[c].append(v)
        I.append(near(n))
        C.append(n >= 4 and sum(I[-5:]) >= 3 and grip < 0)
        count.append(count[-1] + 1 if C[-1] else 0)
        came = not by_eye or ks[n] > ks[n - 1]
        good = not by_eye or int(m["kind"][ks[n]]) in (0, 5)
        tail = 0
        if by_eye and changed is not None:
            for k in range(ks[n], changed, -1):
                if int(m["kind"][k]) != 2:
                    break
                tail += 1
        if by_eye and not opened and tail >= 10:
            event = ("盘子不见了", n)
        elif count[-1] >= 12 and came and good:
            event = ("放好了", n)
        elif n == 300:
            event = ("没报", n)
    out |= {"in": I, "ok": C, "count": count, "plate": plate, "k": ks}
    if event and event[0] != "没报":                                # 停住：锁在报的那一步，爪子 0
        p0, q0, Q = H[n], z["state_eef_quat"][n], z["state_eef_quat"]
        out["cmd"] += [np.r_[cap(p0 - H[t], 0.05) / 0.05, cap(quat_turn(q0, Q[t]), 0.5) / 0.5, 0.0] for t in range(n, min(n + 20, most))]
    return out, event, changed, len(sent)


def walk_differ(z, arm, m, out, event, changed):
    """→ [哪一列不同]。"""
    meta, bad = json.loads(str(z["meta"])), []
    if event is None or [event[0], event[1]] != [meta["event"]["kind"], meta["event"]["step"]] or changed != meta["changed"]:
        return [f"报的事：推出来 {event}、拿起来 {changed}"]
    T = event[1]
    close = lambda a, b, tol: np.shape(a) == np.shape(b) and bool((np.abs(np.asarray(a, float) - np.asarray(b, float)) <= tol).all())
    bad += [] if close(out["cmd"], z["action_cmd"], TINY) else ["实发的命令"]
    bad += [f"walk_{c}" for c in ("u", "a", "B", "w", "S") if not close(out[c], z[f"walk_{c}"], TINY)] + ([] if out["over"] == z["walk_over"].tolist() else ["walk_over"])
    bad += [f"again_{c}" for c in ("open", "new") if out[c] != z[f"again_{c}"].tolist()] + [f"again_{c}" for c in ("seen", "aim", "goal") if not close(out[c], z[f"again_{c}"], TINY)]
    bad += [f"rule_{c}" for c in ("in", "ok", "count") if [int(v) for v in out[c]] != z[f"rule_{c}"].astype(int).tolist()]
    F = np.concatenate([z["fed_hand"][:, :, :2], z["fed_things"][:, :, 0, :2], z["fed_things"][:, :, 3, :2]], -1)
    bad += [] if close(out["fed"], F, 1e-6) else ["喂给模型的"]
    if arm in ("see", "shape"):
        bad += [] if out["k"][:T + 1] == z["hand_k"].tolist() else ["hand_k"]
        bad += [] if close(1000 * out["plate"][:T + 1], 1000 * z["hand_plate"], 1e-6) else ["hand_plate"]
        bad += [] if [int(m["of"][k]) for k in out["k"][:T + 1]] == z["hand_of"].tolist() and [int(m["kind"][k]) for k in out["k"][:T + 1]] == z["hand_kind"].tolist() else ["hand_of、hand_kind"]
        bad += [] if [0 if n and out["k"][n] == out["k"][n - 1] else out["k"][n] - (out["k"][n - 1] if n else -1) for n in range(T + 1)] == z["hand_new"].tolist() else ["hand_new"]
    return bad


# ======================================================================
# 一局 → 一行
# ======================================================================
def tipped(q0, q):
    """开局朝上的那条轴离竖直几度。"""
    r = lambda v: (2 * (v[0] * v[2] - v[1] * v[3]), 2 * (v[1] * v[2] + v[0] * v[3]), 1 - 2 * (v[0] * v[0] + v[1] * v[1]))
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(r(q0), r(q)))))))


mm = lambda a, b: 1000 * math.hypot(a[0] - b[0], a[1] - b[1])


def upright(q0, q):
    """开局竖直的那根轴，现在朝哪边：先用 q0 的反着转，再用 q 转。"""
    def turn(v, r, sign):
        x, y, z = (sign * a for a in r[:3])
        w, u = r[3], np.array([x, y, z])
        return v + 2 * np.cross(u, np.cross(u, v) + w * v)
    q0, q = q0 / math.sqrt(q0 @ q0), q / math.sqrt(q @ q)
    return turn(turn(np.array([0.0, 0.0, 1.0]), q0, -1), q, 1)


def wedge(a, b):
    c = np.cross(a, b)
    return math.degrees(math.atan2(math.sqrt(float(c @ c)), float(a @ b)))


def streak(marks):
    """→ (最长连着几个, 头一个是第几个)。"""
    best, start = (0, None), None
    for i, v in enumerate([*marks, False]):
        if v:
            start = i if start is None else start
        elif start is not None:
            best, start = (i - start, start) if i - start > best[0] else best, None
    return best


def job(a):
    root, (batch, cell, arm, e) = a
    path = f"{batch}/steps/{cell}_{arm}_ep{e:03d}.npz"
    with np.load(Path(root) / path) as f:
        z = {k: f[k] for k in f.files if not k.startswith(("cap_", "contact_", "goal_", "pred_", "slide_"))}
    X, Q, meta = z["state_obj_pos"], z["state_obj_quat"], json.loads(str(z["meta"]))
    bad, m, changed, out, new = [], None, None, None, arm in ("shape", "fed")
    if arm != "truth":
        m = eyes_new(z) if new else eyes_old(z)
        bad += eyes_differ(z, m, new)
    if new:                                                         # 手上的数以后的，从存下的报告算
        m |= {k: z[f"eye_{k}"] for k in ("a", "pos", "of", "kind")}
    if arm in ("see", "shape") and m["kind"][0] != 0:               # 第 0 份没看清：一步不动
        event = ("没看到盘子", 0)
        bad += [] if [meta["event"]["kind"], meta["event"]["step"]] == list(event) and len(X) == 1 and "action_cmd" not in z else ["报的事"]
    else:
        out, event, changed, _ = walk(z, arm, m)
        bad += walk_differ(z, arm, m, out, event, changed)
    kind, T = event or ("没推出来", 0)
    r = {"path": path, "bad": bad, "steps": len(X) - 1, "frames": 0 if m is None else len(m["n"]), "batch": batch, "cell": cell, "arm": arm, "e": e, "T": T, "event": kind, "lift": changed,
         "bump": any(1000 * math.dist(X[-1][i], X[0][i]) >= 20 or tipped(Q[0][i], Q[-1][i]) >= 30 for i in (1, 2)), "won": False, "right": False, "wrong": "没放成", "at": None}
    if T:
        J = z["judge"].tolist()
        first = next((n for n in range(1, T + 1) if J[n - 1][0]), None)
        r |= {"won": first is not None, "first": first, "end": mm(X[-1][0], X[-1][3])}
        if kind == "放好了":
            good, still, free = J[T - 1][0], J[-1][0], not any(J[-1][1:])
            r |= {"at": T, "right": good and still and free, "off": mm(X[T][0], X[T][3]), "wait": out["count"][T] - 12, "wrong": None if good and still and free else "报早了" if not good else "停住以后又不成立了" if not still else "手还碰着"}
        else:
            r["wrong"] = "误停" if kind == "盘子不见了" else "没报" if first else "没放成"
        if changed is not None:
            r["door"] = next((n for n in range(changed, T + 1) if not out["open"][n - 1]), None)
            n = max([n for n in range(changed + 1, T + 1) if out["new"][n - 1]], default=changed)
            r["known"] = mm(out["seen"][n - 1], X[n][3])
    if arm in ("see", "shape"):
        real, kinds, names = z["eye_plate"], m["kind"].tolist(), KIND if new else OLD_KIND
        r |= {"kinds": [kinds.count(i) for i in range(len(names))], "asks": int(m["looked"][1:].sum()), "gots": int(m["found"][1:].sum()), "held": [mm(out["plate"][n], X[n][3]) for n in range(T + 1)] if out else []}
        if T:
            k = out["k"][T]
            of = int(m["of"][k])
            if kind == "放好了":
                r |= {"ages": [T - k, k - of, T - of], "state": names[kinds[k]]}
                bad += [] if [meta["event"].get("age"), meta["event"].get("state")] == [T - of, names[kinds[k]]] else ["报的时候写的几步以前、什么状态"]
            if changed is not None:
                r["split"] = [mm(out["plate"][T], X[T][3]), mm(m["pos"][of], real[of]), mm(X[T][3], real[of])]
    if arm == "shape":
        span = [] if changed is None else list(range(changed + 1, T + 1))
        well = [kinds[n] == 0 for n in span]
        gap, axis = [mm(m["pos"][n], real[n]) for n in span], [upright(Q[0][3], Q[n][3]) for n in span]
        mine = [z["eye_turn"][n] @ np.array([0.0, 0.0, 1.0]) for n in span]
        long, start = streak([not w for w in well])
        r |= {"span": len(span), "errs": [g for g, w in zip(gap, well) if w], "stale": [g for g, w in zip(gap, well) if not w], "row": streak([w and g > 10 for g, w in zip(gap, well)])[0], "lost": [long, None if start is None else span[start]],
              "lean": [[wedge(v, np.array([0.0, 0.0, 1.0])), wedge(u, np.array([0.0, 0.0, 1.0])), wedge(v, u)] for v, u, w in zip(mine, axis, well) if w], "lose": [[kinds[n], float(m["area"][n] / m["big"][n]), wedge(u, np.array([0.0, 0.0, 1.0]))] for n, u, w in zip(span, axis, well) if not w],
              "back": sum(bool(m["looked"][n] and m["found"][n] and kinds[n] == 0) for n in range(1, len(kinds))), "over": int(m["again"].sum()), "laps": int(m["rounds"].sum(1).max()), "memory": meta["last"]["memory"]}
    if batch == "gone" and T:
        g = z["action_cmd"][:, 6].tolist()
        r |= {"both": bool(J[-1][1] and J[-1][2]), "opened": changed is None or any(v < 0 for v in g[changed:])}
        r["stopped"] = kind == "盘子不见了" and r["both"] and not r["opened"] and len(g) - T == 20
    if batch == "time":                                             # 当场量的，从 0 排队
        t, late, ms = 0.0, 0, 1000 * z["eye_sec"]
        for n in range(1, len(ms)):
            t = max(t, 50 * n) + ms[n]
            late += t > 50 * int(m["a"][n])
        r["behind"] = [int(late), len(ms) - 1]
    return r


# ======================================================================
# 报表里的数
# ======================================================================
def share_at(v, q):
    v = sorted(v)
    at = (len(v) - 1) * q
    lo = math.floor(at)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (at - lo)


def five(v):
    v = [a for a in v if a is not None]
    return {"个": len(v)} | ({"中位": float(share_at(v, 0.5)), "95%": float(share_at(v, 0.95)), "最小": float(min(v)), "最大": float(max(v))} if v else {})


def said(x):
    return f"{x.numerator}/{x.denominator}"


def band(cells, table):
    """每格 [(起点, 差)]：先按格平均再等权。每个起点在一格里的个数都一样的时候，分母就是定数，整数加起来排队就行。"""
    k, sums, every = len(cells), 0, [d for g in cells for _, d in g]
    for g in cells:
        s, c = [0] * 50, Counter()
        for a, d in g:
            s[a] += d
            c[a] += 1
        if len(c) != 50 or len(set(c.values())) != 1:
            raise ValueError("起点不齐")
        sums = sums + np.array(s)[table].sum(1) * (600 // len(g))      # 都通到分母 600
    order, unit = np.sort(sums).tolist(), Fraction(100, 600 * k)
    at = lambda p: (lambda i, f: order[i] + f * (order[min(i + 1, len(order) - 1)] - order[i]))(int(p * (len(order) - 1)), p * (len(order) - 1) - int(p * (len(order) - 1)))
    up, down = sum(d > 0 for d in every), sum(d < 0 for d in every)
    both = min(Fraction(1), Fraction(2 * sum(math.comb(up + down, i) for i in range(min(up, down) + 1)), 2 ** (up + down))) if up + down else Fraction(1)
    return {"diff": said(sum(Fraction(100 * sum(d for _, d in g), len(g)) for g in cells) / k), "lo": said(Fraction(at(Fraction(25, 1000))) * unit), "hi": said(Fraction(at(Fraction(975, 1000))) * unit), "对": len(every), "多": up, "少": down, "McNemar": said(both)}


SPLIT, LEAN = ("停下时手上的离真盘子", "那一眼就偏的", "那以后真盘子挪了的"), ("对出来的", "真的", "两根轴的夹角")


def clear(Y):
    """新看图那几样：第三条数的，和旁边一起报的。"""
    pull = lambda k: [v for r in Y for v in r[k]]
    errs, off, lean = pull("errs"), pull("lose"), pull("lean")
    n = sum(r["span"] for r in Y)
    return {"看清": {"张": n, "对上了": len(errs), "超过 10 毫米": sum(v > 10 for v in errs), "最长连着超过": max([r["row"] for r in Y], default=0), "差": five(errs) | ({"99%": float(share_at(errs, 0.99))} if errs else {}), "没对上": n - len(errs), "最长连着没对上": max([r["lost"][0] for r in Y], default=0), "一张都没有没对上的局": sum(r["span"] > 0 and not r["lost"][0] for r in Y), "留着旧位置的差": five(pull("stale"))},
            "歪": {k: five([v[i] for v in lean]) for i, k in enumerate(LEAN)} | {"没对上的看得见几成": five([v[1] for v in off]), "没对上的真盘子歪几度": five([v[2] for v in off]), "没对上的各是": {k: sum(v[0] == i for v in off) for i, k in enumerate(KIND) if i}},
            "找回来的当张对上了": sum(r["back"] for r in Y), "从头对过": sum(r["over"] for r in Y), "一张最多几轮": max([r["laps"] for r in Y], default=0), "显存最多": five([r["memory"] / 1048576 for r in Y])}


def numbers(rows):
    at = {(r["batch"], r["cell"], r["arm"], r["e"]): r for r in rows}
    of = lambda c, w: [r for r in rows if (r["batch"], r["cell"], r["arm"]) == ("main", c, w)]
    table = np.random.default_rng(20280302).integers(0, 50, (10_000, 50))
    gap = lambda c, a, b, k: [(r["e"] % 50, int(r[k]) - int(at["main", c, b, r["e"]][k])) for r in of(c, a)]
    R = {"六条": {"一": band([gap(c, "shape", "truth", "won") for c in CELLS], table), "二": band([gap(c, "shape", "truth", "right") for c in CELLS], table), "四": band([gap("slide", "shape", "see", "won")], table), "五": band([gap(c, "shape", "truth", "bump") for c in CELLS], table)}}
    R["别的差"] = {f"{say} 新看图 − 真值 {NAMES[c]}": band([gap(c, "shape", "truth", k)], table) for k, say in (("won", "放成"), ("right", "说对")) for c in CELLS} | {"说对 新看图 − 旧看图 拿起才滑": band([gap("slide", "shape", "see", "right")], table)}
    R["别的差"] |= {f"{say} 旧看图 − 真值 拿起才滑": band([gap("slide", "see", "truth", k)], table) for k, say in (("won", "放成"), ("right", "说对"))}
    R["各支"] = {}
    for c in CELLS:
        for w in ("truth", "shape") + (("see",) if c == "slide" else ()):
            Y, names = of(c, w), OLD_KIND if w == "see" else KIND
            T = [r for r in Y if r["event"] == "放好了"]
            d = {"局": len(Y), "放成": sum(r["won"] for r in Y), "报了": len(T), "说对": sum(r["right"] for r in Y), "误停": [r["e"] for r in Y if r["event"] == "盘子不见了"], "没动": [r["e"] for r in Y if r["T"] == 0], "没拿起来": [r["e"] for r in Y if r["lift"] is None], "碰倒别的": sum(r["bump"] for r in Y), "没说对": {k: sum(r["wrong"] == k for r in Y) for k in WRONG}, "放成了没报": sum(r["won"] and r["event"] != "放好了" for r in Y),
                 "报在第几步": five([r["at"] for r in T]), "谓词头一次成立": five([r.get("first") for r in Y]), "从头一次成立到报": five([r["at"] - r["first"] for r in T if r["first"]]), "碗最后离真盘子": five([r.get("end") for r in Y]), "门关在第几步": five([r.get("door") for r in Y]), "最后认的离真盘子": five([r.get("known") for r in Y])}
            if w != "truth":
                gaps = [r["door"] - at["main", c, "truth", r["e"]]["door"] for r in Y if r.get("door") is not None and at["main", c, "truth", r["e"]].get("door") is not None]
                d |= {"报的时候": {k: five([r["ages"][i] for r in T]) for i, k in enumerate(("最新那份几步以前拍的", "它和手上那一眼差几步", "手上那一眼几步以前"))} | {"手上那一份的状态": {k: sum(r["state"] == k for r in T) for k in names}, "多等了几步": five([r["wait"] for r in T]), "多等过的局": sum(r["wait"] > 0 for r in T)},
                      "状态": {k: sum(r["kinds"][i] for r in Y) for i, k in enumerate(names)}, "按名字重找": [sum(r["asks"] for r in Y), sum(r["gots"] for r in Y)], "手上的差": five([v for r in Y for v in r["held"]]), "拆": {k: five([r["split"][i] for r in Y if "split" in r]) for i, k in enumerate(SPLIT)}, "门比真值那支": five(gaps) | {"早": sum(v < 0 for v in gaps), "晚": sum(v > 0 for v in gaps)}}
            R["各支"][f"{NAMES[c]} {NAMES[w]}"] = d | (clear(Y) if w == "shape" else {})
    new = [r for c in CELLS for r in of(c, "shape")]
    told, right, look = sum(r["event"] == "放好了" for r in new), sum(r["right"] for r in new), clear(new)
    worst = sorted((r for r in new if r["lost"][0]), key=lambda r: (-r["lost"][0], CELLS.index(r["cell"]), r["e"]))
    R["三格新看图"] = {"局": len(new), "报了": told, "说对": right} | look | {"按名字重找": [sum(r["asks"] for r in new), sum(r["gots"] for r in new)], "没对上最久的": [worst[0]["cell"], worst[0]["e"], *worst[0]["lost"]] if worst else None, "拆": {k: five([r["split"][i] for r in new if "split" in r]) for i, k in enumerate(SPLIT)}}
    R["并排"] = {say: {"救": [r["e"] for r in of("slide", "shape") if r[k] and not at["main", "slide", "see", r["e"]][k]], "丢": [r["e"] for r in of("slide", "shape") if at["main", "slide", "see", r["e"]][k] and not r[k]]} for k, say in (("right", "说对"), ("won", "放成"))}
    G, E = [r for r in rows if r["batch"] == "gone"], [r for r in rows if r["batch"] == "none"]
    R["半路没了"] = {"局": len(G), "报放好了": sum(r["event"] == "放好了" for r in G), "停对": sum(r.get("stopped", False) for r in G), "没拿起来": sum(r["lift"] is None for r in G), "逐局": [[r["e"], r["lift"], r["event"], r["T"], None if r["lift"] is None else r["T"] - r["lift"], r.get("both"), r.get("opened"), r.get("stopped", False)] for r in G]}
    R["一开始就没有"] = {"局": len(E), "没动、报没看到": sum(r["event"] == "没看到盘子" and r["T"] == 0 for r in E), "逐局": [[r["e"], r["event"], r["T"]] for r in E]}
    R["报错的"] = [[r["cell"], r["arm"], r["e"], r["at"], round(r["off"], 3), r["wrong"]] for c in CELLS for w in ("truth", "shape", "see") for r in of(c, w) if r["event"] == "放好了" and not r["right"]]
    lo, hi, s = {k: Fraction(v["lo"]) for k, v in R["六条"].items()}, Fraction(R["六条"]["五"]["hi"]), look["看清"]
    second = [told > 0 and 100 * right >= 95 * told, right >= 540, lo["二"] > -5]
    third = [s["对上了"] > 0 and 1000 * s["超过 10 毫米"] <= s["对上了"], s["对上了"] > 0 and s["最长连着超过"] < 5]
    V = {"一": lo["一"] > -5, "二": all(second), "二 分": second, "三": all(third), "三 分": third, "四": lo["四"] > -5, "五": hi < 2, "六": R["半路没了"]["报放好了"] == 0 and R["半路没了"]["停对"] >= 38}
    R["判"] = V | {"都过": all(V[k] for k in "一二三四五六")}
    return R


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--only")
    a = p.parse_args()
    want = [tuple(x) for x in json.loads(Path(a.only).read_text())] if a.only else todo()
    with Pool(a.jobs) as pool:
        rows = pool.map(job, [(a.root, x) for x in want], chunksize=2)
    late = [r["behind"] for r in rows if "behind" in r]
    print(json.dumps({"逐步": {"局": len(rows), "步": sum(r["steps"] for r in rows), "张": sum(r["frames"] for r in rows), "不同": [[r["path"], r["bad"]] for r in rows if r["bad"]]}, "晚于钟": [sum(x) for x in zip(*late)], "数": None if a.only else numbers(rows)}, ensure_ascii=False))
