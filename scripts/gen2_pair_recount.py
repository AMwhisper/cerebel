"""碗也靠看（Y）的另一份复算：只用 numpy 和标准库，不导入 cerebel，不看报表那边和 perception/pair.py 怎么写。

    python scripts/gen2_pair_recount.py runs/gen2_pair --tables 两个JSON所在的目录 [--jobs 14] [--only 清单.json]
    python scripts/gen2_pair_recount.py runs/gen2_pair --tables 目录 --places      # 三张表：从存下的示教圈、圈里的深度、那一刻的状态重算

从存下的原始东西（没收过的圈、圈里的深度、存在分数、找到没有、标定，真跑的状态和策略给的命令，裁判读的）逐步重算：
  眼睛：去掉手的点、模板、没见过的、三个起点、五种状态、什么时候找、到手步、参考点；
  中间层收到的：哪一份到手了，歪，拿在手里怎么搬，别的填老地方；完美的眼睛从真的状态另推；
  规则乙、P 的门、认、三本账、喂给模型的水平位置、实发的命令，停住的 20 步；报在第几步、报什么；两个拿起来、两个头一次张爪；
再数出放成、说对、关一、五条判据和报表里的数。状态、整数、真假要完全一样；对出来的位置差不到 0.001 毫米；手上的数以后的从存下的报告重算，位置差不到 1e-6 毫米，命令、账差不到 1e-9。→ 标准输出一份 JSON。
换的算法：朝向用周围各点的奇异值分解，每一轮把阻尼当成另外六行用最小二乘解，转动都走四元数，歪用转角和转轴算。
跑完以后加的例外只有一处（LET，2027-01-01，docs/gen2/pair.md“跑完以后加的例外”）：一局的盘子，那几栏从第 147 张起许差一点；照旧逐栏报出来，另给一份“这一局的盘子用存下的”的数，好查报表里不同的是不是都由它来。
"""
import argparse
import json
import math
from collections import Counter
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SIZE, NEED, SHARE, GAP = 512, 200, 0.8, 10                          # 图多大，至少几个点，见过最大的几成，两只钟
LAPS, TURN_COST, POINTS, CLOSE = 60, 3000.0, 400, (0.05, 0.0005)    # 对：最多几轮，转角的阻尼，最多几个点，走多小就停
OLD_BOWL, OLD_PLATE = (-90.76 / 1000, -0.09 / 1000), (48.57 / 1000, -19.22 / 1000)      # N 的两个水平老地方
ONE, KEEP, GET, PUSH = 0.27 * 0.05, 0.6, 0.4, 0.4                   # 命令 1 手最后多走几米；每步留几成、走掉几成；最多多发多少
CELLS, WHAT, THING, ROW = ("here", "bowl", "reach", "moved", "slide"), ("bowl", "plate"), ("碗", "盘子"), (0, 3)
NAMES = {"here": "原位", "bowl": "碗开局就挪", "reach": "去抓的路上碗滑开", "moved": "盘子开局就挪", "slide": "拿起才滑盘子", "truth": "真值", "ideal": "完美的眼睛", "pair": "看图"}
KIND = ("对上了", "没找到", "不在了", "点太少", "没对上")
WRONG = ("误停", "没放成", "没报", "报早了", "停住以后又不成立了", "手还碰着")
PHASE, FROM = ("拿起来以前", "拿在手里", "张爪以后"), ("上一次的", "跟着手动", "从头")
TINY = 1e-9
# 跑完以后加的例外，Jingqi 2027-01-01 批的（“放行这一局”）：这一局、这一样、这几栏、从这一张起，别处一律照旧。
# 每一栏：乘多少，最多许差多少。位置、平移是毫米；转角照离中心 100 毫米处（盘子没有这么大）换成毫米；几成的、几轮的毫米管不到，几成的另加一条 0.01，几轮的只报。
LET = {"path": "main/steps/moved_pair_ep837.npz", "what": "plate", "from": 147, "columns": {"pos": (1e3, 0.05), "move": (1.0, 0.05), "turn": (100.0, 0.05), "fit": (1.0, 0.01), "three": (1.0, 0.01), "rounds": (1.0, LAPS)}}
T_ = {}                                                             # 表：手的外框、三张表


def tables(where):
    hand = json.loads((Path(where) / "pair_hand.json").read_text())["外框"]
    T_["box"] = [(np.array(hand[k]["下"]), np.array(hand[k]["上"])) for k in ("手掌", "左指", "右指")]
    p = Path(where) / "pair_places.json"
    if p.exists():
        T_.update({k: np.array(v, float) for k, v in json.loads(p.read_text()).items() if k in ("c", "Q0", "obj_pos", "obj_quat", "site_pos", "fixture_qpos")})


def todo():
    out = [("main", c, w, e) for c in CELLS for w in ("truth", "ideal", "pair") for e in range(800, 900)] + [("check", c, "fed", e) for c in CELLS for e in range(800, 820)]
    out += [(f"gone_{w}", "here", "pair", e) for w in WHAT for e in range(800, 840)] + [(f"none_{w}", "here", "pair", e) for w in WHAT for e in range(800, 810)]
    return out + [("old", c, "truth", e) for c in ("here", "moved", "slide") for e in range(400, 410)] + [("time", "here", "pair", e) for e in range(800, 810)]


# ======================================================================
# 四元数（xyzw）
# ======================================================================
def quat_mul(p, q):
    v = p[3] * q[:3] + q[3] * p[:3] + np.cross(p[:3], q[:3])
    return np.r_[v, p[3] * q[3] - p[:3] @ q[:3]]


def quat_inv(q):
    return np.r_[-q[:3], q[3]] / (q @ q)


def rotate(q, v):
    """拿 q 转一堆向量。"""
    q = q / math.sqrt(q @ q)
    v = np.asarray(v, float)
    c = np.cross(q[:3], v)
    return v + 2 * (q[3] * c + np.cross(q[:3], c))


def quat_of(R):
    """旋转矩阵 → 四元数：取四个里最大的那个先算。"""
    d = np.array([1 + R[0, 0] - R[1, 1] - R[2, 2], 1 - R[0, 0] + R[1, 1] - R[2, 2], 1 - R[0, 0] - R[1, 1] + R[2, 2], 1 + R[0, 0] + R[1, 1] + R[2, 2]])
    i = int(d.argmax())
    rows = ([d[0], R[0, 1] + R[1, 0], R[0, 2] + R[2, 0], R[2, 1] - R[1, 2]], [R[0, 1] + R[1, 0], d[1], R[1, 2] + R[2, 1], R[0, 2] - R[2, 0]], [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], d[2], R[1, 0] - R[0, 1]], [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], d[3]])
    q = np.array(rows[i])
    return q / math.sqrt(q @ q)


def swing(axis):
    """竖轴现在的方向 → 最小的转动，用转角和转轴。"""
    side = math.hypot(axis[0], axis[1])
    if side < 1e-300:
        return np.array([0.0, 0.0, 0.0, 1.0])
    half = math.atan2(side, axis[2]) / 2
    return np.array([-axis[1] / side * math.sin(half), axis[0] / side * math.sin(half), 0.0, math.cos(half)])


Z = np.array([0.0, 0.0, 1.0])
spun = lambda q: math.degrees(2 * math.atan2(q[2], q[3]))           # 去掉歪以后绕竖轴转了几度


# ======================================================================
# 圈、点、手
# ======================================================================
def eroded(m):
    a = np.pad(m.astype(np.int8), 1)
    return sum(a[1 + i:a.shape[0] - 1 + i, 1 + j:a.shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)) == 9


def cloud(ring, deep, cam, hand):
    """圈收过 1 像素 → 三维点（毫米）→ 去掉手里的。hand：手的位置、朝向、两指张开。→ (点, 行, 列, 看得见的面积 平方米, 去掉了几个)。"""
    keep = eroded(ring)
    d = deep[keep[ring]].astype(np.float64)
    v, u = np.nonzero(keep)
    pos, mat, fovy = cam
    f = (SIZE / 2) / math.tan(math.radians(fovy) / 2)
    x, y = (u + 0.5 - SIZE / 2) / f * d, (SIZE / 2 - v - 0.5) / f * d
    p = 1000 * np.stack([pos[k] + mat[k, 0] * x + mat[k, 1] * y - mat[k, 2] * d for k in range(3)], 1)
    at = rotate(quat_inv(hand[3:7]), p - 1000 * hand[:3])
    out = np.ones(len(p), bool)
    for (lo, hi), open_ in zip(T_["box"], (0.0, 1000 * hand[7], 1000 * hand[8])):      # 手指张开多少，挪的是外框
        slid = np.array([0.0, open_, 0.0])
        out &= ~np.all([(at[:, k] - slid[k] >= lo[k]) & (at[:, k] - slid[k] <= hi[k]) for k in range(3)], axis=0)
    return p[out], v[out], u[out], float(np.square(d[out]).sum() / f / f), int((~out).sum())


# ======================================================================
# 对形状
# ======================================================================
def mould(p, v, u, cam):
    """第 0 张 → 模板：{o, 每个点, 朝向（没有的是空值）, 像素 → 第几个点（没有的是 −1）}，毫米。"""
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
    return {"o": p.mean(0), "p": p, "way": way, "at": at[2:-2, 2:-2], "f": (SIZE / 2) / math.tan(math.radians(cam[2]) / 2)}


def touch(m, p, t, q, cam):
    """现在的点照 (t, 四元数 q) 搬回第 0 张 → (离 o, 差，没有对应的是空值, 朝向, 没见过的)。"""
    x = rotate(quat_inv(q), p - m["o"] - t)
    c = np.einsum("ji,nj->ni", cam[1], x + m["o"] - 1000 * cam[0])
    e, way, blind = np.full(len(p), np.nan), np.full((len(p), 3), np.nan), np.zeros(len(p), bool)
    ahead = np.flatnonzero(c[:, 2] < 0)
    z = -c[ahead, 2]
    u, v = np.floor(SIZE / 2 + m["f"] * c[ahead, 0] / z), np.floor(SIZE / 2 - m["f"] * c[ahead, 1] / z)
    seen = (u >= 0) & (u < SIZE) & (v >= 0) & (v < SIZE)
    ahead, k = ahead[seen], m["at"][v[seen].astype(int), u[seen].astype(int)]
    ahead, k = ahead[k >= 0], k[k >= 0]
    d = x[ahead] + m["o"] - m["p"][k]
    far = np.einsum("ij,ij->i", d, d)
    blind[ahead[(far >= 100) & (d @ cam[1][:, 2] < 0)]] = True      # 相机朝后的那根轴上更小 = 更远
    good = (far < 100) & ~np.isnan(m["way"][k, 0])
    ahead, k, d = ahead[good], k[good], d[good]
    e[ahead], way[ahead] = np.einsum("ij,ij->i", d, m["way"][k]), m["way"][k]
    return x, e, way, blind


def settle(m, p, t, q, cam):
    """→ (t, q, 对得上几成, 没见过的占几成, 解了几轮)。"""
    done = 0
    while done < LAPS:
        x, e, way, _ = touch(m, p, t, q, cam)
        k = np.flatnonzero(~np.isnan(e))
        if len(k) < 30:
            break
        s = 6.0 if done < 8 else 3.0
        w = np.clip(1 - (e[k] / s) ** 2, 0, None)                   # 权的平方根
        arm = np.stack([x[k, 1] * way[k, 2] - x[k, 2] * way[k, 1], x[k, 2] * way[k, 0] - x[k, 0] * way[k, 2], x[k, 0] * way[k, 1] - x[k, 1] * way[k, 0]], 1)
        A = np.r_[np.c_[way[k], arm] * w[:, None], np.diag(np.sqrt([0.001] * 3 + [TURN_COST] * 3))]
        h = np.linalg.lstsq(A, np.r_[-w * e[k], np.zeros(6)], rcond=None)[0]
        a = math.sqrt(float(h[3:] @ h[3:]))
        h = h * min(1.0, 0.15 / a) if a else h
        far = math.sqrt(float(h[:3] @ h[:3]))
        step, a = h[:3] * min(1.0, 8.0 / far) if far else h[:3], min(a, 0.15)
        half = 0.5 if a < 1e-9 else math.sin(a / 2) / a
        q = quat_mul(q, np.r_[-h[3:] * half, math.cos(a / 2)])      # 往右乘反着的那一小转
        q = q / math.sqrt(q @ q)
        t = t - rotate(q, step)
        done += 1
        if min(far, 8.0) < CLOSE[0] and a < CLOSE[1]:
            break
    _, e, _, blind = touch(m, p, t, q, cam)
    hit = int((np.abs(e[~np.isnan(e)]) < 2).sum())
    return t, q, hit / (len(p) - int(blind.sum())) if 10 * hit >= 3 * len(p) else 0.0, int(blind.sum()) / len(p), done


# ======================================================================
# 一局的眼睛
# ======================================================================
COLUMNS = ("n", "looked", "found", "count", "gone", "area", "big", "big_of", "why", "of", "pos", "inside_n", "fresh", "fit", "unseen", "move", "turn", "used", "three", "start", "rounds", "spot")


def eyes(z):
    """两样从第 0 张起逐张重算 → {哪一样: 各列}，到手步。"""
    N, cam, none, c = len(z["eye_a"]), (z["cam_pos"], z["cam_mat"], float(z["cam_fovy"])), [math.nan] * 3, T_["c"]
    rows, asks = {w: [] for w in WHAT}, np.zeros(N, bool)
    for i, w in enumerate(WHAT):
        cut = np.r_[0, np.cumsum(z[f"{w}_inside_n"])]
        have, top, top_at, well, asked, m, t, q, hand0, hold = False, 0.0, -1, -1, -1, None, np.zeros(3), np.array([0.0, 0, 0, 1]), None, none
        for k in range(N):
            ask = (well < 0 or k - well >= GAP) and (asked < 0 or k - asked >= GAP)
            asked = k if ask else asked
            asks[k] |= ask
            got = ask and bool(np.isfinite(z[f"{w}_box"][k]).all())
            have = have or got
            ring, hand = np.unpackbits(z[f"{w}_ring"][k]).reshape(SIZE, SIZE).astype(bool), z["eye_hand"][k]
            p, v, u, area, gone = cloud(ring, np.resize(z[f"{w}_inside"][cut[k]:cut[k + 1]], ring.sum()), cam, hand)
            n, s = len(p), float(z[f"{w}_score"][k])
            if have and s > 0 and n >= NEED and area > top:
                top, top_at = area, k
            kind = 1 if not have else 2 if not s > 0 else 3 if n < NEED else 4
            fit, blind, move, turn, used, laps, three, start = math.nan, math.nan, none, [none] * 3, 0, [0] * 3, [math.nan] * 3, -1
            if kind == 4 and k == 0:
                m, kind, hand0 = mould(p, v, u, cam), 0, hand
                move, turn = t.tolist(), np.eye(3).tolist()
            elif kind == 4 and m is not None:
                part = p[::math.ceil(n / POINTS)]
                used = len(part)

                def tried(j, t1, q1, best):
                    r = settle(m, part, t1, q1, cam)
                    three[j], laps[j] = r[2], r[4]
                    return (r, j) if best is None or r[2] > best[0][2] else best
                best = tried(0, t, q, None)
                if best[0][2] < 0.9:                                # 跟着手：那一刻的中心，先到手里去，再从现在的手里出来
                    inside = rotate(quat_inv(hand0[3:7]), m["o"] + t - 1000 * hand0[:3])
                    best = tried(1, rotate(hand[3:7], inside) + 1000 * hand[:3] - m["o"], quat_mul(hand[3:7], quat_mul(quat_inv(hand0[3:7]), q)), best)
                if best[0][2] < 0.6 and area >= SHARE * top:
                    best = tried(2, part.mean(0) - m["o"], np.array([0.0, 0, 0, 1]), best)
                (t1, q1, fit, blind, _), start = best
                move, turn = t1.tolist(), rotate(q1, np.eye(3)).T.tolist()
                if fit >= 0.6:
                    kind, t, q, hand0 = 0, t1, q1, hand
            if kind == 0:
                well, hold = k, ((m["o"] + t + rotate(q, c[i])) / 1000).tolist()
            rows[w].append((k, ask, got, n, gone, area, top, top_at, kind, well, hold, int(ring.sum()), kind == 0, fit, blind, move, turn, used, three, start, laps, (p.mean(0) / 1000).tolist() if n else none))
    clock, arrive = 0, []
    for k in range(N):
        clock = 0 if k == 0 else max(clock, 50 * k) + (160 if asks[k] else 40)
        arrive.append(math.ceil(clock / 50))
    return {w: {a: np.array(b) for a, b in zip(COLUMNS, zip(*v))} for w, v in rows.items()}, np.array(arrive)


WHOLE = ("n", "looked", "found", "count", "gone", "big_of", "why", "of", "fresh", "inside_n", "used", "start", "rounds")
NEARLY = (("pos", 1e3, 1e-3), ("spot", 1e3, 1e-3), ("area", 1e6, 1e-6), ("big", 1e6, 1e-6), ("move", 1.0, 1e-3), ("turn", 1.0, 1e-5), ("fit", 1.0, 1e-9), ("unseen", 1.0, 1e-9), ("three", 1.0, 1e-9))


def eyes_differ(z, m, arrive):
    """→ [哪一栏不同]。位置、平移差不到 0.001 毫米，旋转 1e-5，几成一样。"""
    bad = [] if np.array_equal(z["eye_a"], arrive) else ["eye_a"]
    bad += [] if all(np.array_equal(z[f"{w}_a"], arrive) for w in WHAT) else ["两样的到手步"]
    for w in WHAT:
        bad += [f"{w}_{k}" for k in WHOLE if not np.array_equal(z[f"{w}_{k}"].astype(np.int64), m[w][k].astype(np.int64))]
        for k, unit, tol in NEARLY:
            a, b = z[f"{w}_{k}"] * unit, m[w][k].astype(float) * unit
            bad += [] if np.array_equal(np.isnan(a), np.isnan(b)) and (np.abs(a - b)[~np.isnan(a)] < tol).all() else [f"{w}_{k}"]
    return bad


def let_go(path, z, m, bad):
    """不同的栏里，例外管得到的挑出来 → (照旧不许的, 放行的逐栏：几张不同、头一张、最多差多少)。空值要一样，第 147 张以前要照旧差不多，差不许过线。"""
    if path != LET["path"]:
        return bad, {}
    w, stay, told = LET["what"], [], {}
    usual = {k: tol / unit for k, unit, tol in NEARLY} | {"rounds": 0.5}
    for name in bad:
        k = name[len(w) + 1:] if name.startswith(f"{w}_") else None
        unit, most = LET["columns"].get(k, (0, -1))
        if most < 0:
            stay.append(name)
            continue
        a, b = (np.asarray(v, float).reshape(len(z["eye_a"]), -1) for v in (z[name], m[w][k]))
        d = np.where(np.isnan(a), 0.0, np.abs(a - b))
        far = unit * (d.max(1) if k in ("three", "rounds") else np.sqrt((d ** 2).sum(1)))
        rows = np.flatnonzero((d >= usual[k]).any(1))
        if np.array_equal(np.isnan(a), np.isnan(b)) and len(rows) and rows[0] >= LET["from"] and far.max() <= most:
            told[name] = {"不同的张": len(rows), "头一张": int(rows[0]), "最多差": float(far.max()), "在第几张": int(far.argmax())}
        else:
            stay.append(name)
    return stay, told


# ======================================================================
# 中间层收到的、规则乙、P 的账
# ======================================================================
def quat_turn(q0, q):
    """从 q 转到 q0 的转动向量。"""
    r = quat_mul(q0, np.r_[-q[:3], q[3]])
    size = float(np.linalg.norm(r[:3]))
    return np.zeros(3) if size < 1e-15 else r[:3] / size * 2 * math.atan2(size, abs(r[3])) * (1 if r[3] >= 0 else -1)


def cap(v, most):
    n = float(np.linalg.norm(v))
    return v if n <= most else v * most / n


def reports(z, arm):
    """每一张 → (到手步, [碗, 盘子] 各 (位置, 竖轴, 最近一次对上的是哪一张, 状态))。完美的眼睛从真的状态另推。"""
    if arm == "pair":
        return z["eye_a"].tolist(), [[(z[f"{w}_pos"][n], z[f"{w}_turn"][max(z[f"{w}_of"][n], 0)][:, 2], int(z[f"{w}_of"][n]), int(z[f"{w}_why"][n])) for w in WHAT] for n in range(len(z["eye_a"]))]
    X, Q = z["state_obj_pos"], z["state_obj_quat"]
    return [0, *range(2, len(X) + 1)], [[(X[n, r], rotate(quat_mul(Q[n, r], quat_inv(Q[0, r])), Z), n, 0) for r in ROW] for n in range(len(X))]


def walk(z, arm):
    """真跑的一局照规矩推一遍 → (推出来的各列, 报的是什么、第几步, 中间层认的拿起来、头一次张爪)。"""
    X, H, HQ, W, raw = z["state_obj_pos"], z["state_eef_pos"], z["state_eef_quat"], z["state_gripper_qpos"], z["walk_raw"]
    eye, most, last = arm in ("pair", "ideal"), len(X) - 1, len(raw)
    a, R = reports(z, arm) if eye else (None, None)
    old_b, old_p = np.array(OLD_BOWL), np.array(OLD_PLATE)
    out = {c: [] for c in ("u", "a", "B", "w", "S", "over", "open", "new", "seen", "aim", "goal", "fed", "cmd", "k", "held", "bowl", "plate", "qb", "qp", "plain", "in", "ok", "count")}
    changed = opened = over = None
    k = 0

    def look(n):
        """第 n 步手上的：存进 out，→ 碗、盘子（给中间层的）。"""
        nonlocal k
        if not eye:
            b, p = X[n, 0], X[n, 3]
            out["plain"].append((b, p))
        else:
            while k + 1 < len(a) and a[k + 1] <= n:
                k += 1
            (b, ab, of, _), (p, ap, *_) = R[k]
            out["plain"].append((b, p))
            held = changed is not None and n > changed and opened is None
            if held:
                back = quat_inv(HQ[of])
                b, ab = H[n] + rotate(HQ[n], rotate(back, b - H[of])), rotate(HQ[n], rotate(back, ab))
            out["k"].append(k)
            out["held"].append(held)
            out["qb"].append(quat_mul(swing(ab), T_["Q0"][0]))
            out["qp"].append(quat_mul(swing(ap), T_["Q0"][1]))
        out["bowl"].append(b)
        out["plate"].append(p)
        b0, p0 = out["plain"][-1]
        out["in"].append(bool(math.sqrt((b0[0] - p0[0]) ** 2 + (b0[1] - p0[1]) ** 2) < 0.03 and b0[2] >= p0[2]))
        return b, p
    b, p = look(0)
    out["ok"].append(False)
    out["count"].append(0)
    z0, d1 = b[2], b[:2] - old_b
    B, w, S, o, aim, away, seen, door = np.zeros(2), np.zeros(2), np.zeros(2), d1, d1, p[:2] - old_p, b[:2], True
    marks, goals, event, n = [(S, o)] * 2, [away] * 2, None, 0
    while event is None and n < last:
        n += 1
        if n % 8 == 1:                                              # 每 8 步叫一次模型：看以前两步，各减自己那时的账
            pair = (max(n - 2, 0), n - 1)
            out["fed"].append([[*(H[t][:2] - s_), *(out["bowl"][t][:2] - o_), *(out["plate"][t][:2] - g_)] for t, (s_, o_), g_ in zip(pair, marks, goals)])
        r = raw[n - 1]
        if changed is not None and over is None and r[6] < 0:
            over = n
        owe, u, add, full = aim - B, np.zeros(2), np.zeros(2), r.astype(np.float64)
        if over is None and math.hypot(*owe) > TINY:
            u = owe / ONE
            size = math.hypot(*u)
            u = u * (PUSH / size) if size > PUSH else u
            low = np.clip(full[:2], -1, 1)
            top = np.clip(low + u, -1, 1)
            add, full = top - low, np.r_[top, full[2:]]
        out["cmd"].append(full)
        grip = float(full[6])
        if changed is not None and grip < 0 and opened is None:
            opened = n
        b, p = look(n)
        B, w = B + ONE * add, KEEP * w + GET * ONE * add
        S, was, fresh = S + w, changed, False
        if changed is not None:
            o = o + w
        elif grip > 0 and b[2] - z0 > 0.03 and W[n][0] - W[n][1] >= 0.002:
            changed, away = n, p[:2] - old_p
            aim = away
        if changed is None:                                         # P：每一步看门、看动没动
            door = door and not (grip > 0 or np.linalg.norm(H[n] - b) < 0.15)
            if door and math.hypot(*(b[:2] - seen)) > 0.001:
                o = b[:2] - old_b
                seen, aim, fresh = b[:2], o, True
        elif was is None:
            seen, door, goals = p[:2], not (over is not None or np.linalg.norm(b - p) < 0.1), [away]
        else:
            door = door and not (over is not None or np.linalg.norm(b - p) < 0.1)
            if door and math.hypot(*(p[:2] - seen)) > 0.001:
                away = p[:2] - old_p
                seen, aim, fresh = p[:2], away, True
        marks, goals = [marks[-1], (S, o)], [goals[-1], away]
        for c, v in (("u", u), ("a", add), ("B", B), ("w", w), ("S", S), ("over", over is not None), ("open", door), ("new", fresh), ("seen", seen), ("aim", aim), ("goal", away)):
            out[c].append(v)
        out["ok"].append(n >= 4 and sum(out["in"][-5:]) >= 3 and grip < 0)
        out["count"].append(out["count"][-1] + 1 if out["ok"][-1] else 0)
        came = not eye or out["k"][n] > out["k"][n - 1]
        good = not eye or R[k][0][3] == 0 and R[k][1][3] == 0
        gone = None
        if eye and opened is None:
            for i in (1, 0):                                        # 两样都没了，报碗
                tail = 0
                while tail < k and R[k - tail][i][3] != 0:
                    tail += 1
                gone = i if tail >= 10 else gone
        if gone is not None:
            event = (f"{THING[gone]}不见了", n)
        elif out["count"][-1] >= 12 and came and good:
            event = ("放好了", n)
        elif n == 300:
            event = ("没报", n)
    if event and event[0] != "没报":                                # 停住：锁在报的那一步，爪子 0
        out["cmd"] += [np.r_[cap(H[n] - H[t], 0.05) / 0.05, cap(quat_turn(HQ[n], HQ[t]), 0.5) / 0.5, 0.0] for t in range(n, min(n + 20, most))]
    return out, event, changed, opened


def walk_differ(z, arm, out, event, changed, opened):
    """→ [哪一列不同]。"""
    meta, bad = json.loads(str(z["meta"])), []
    if event is None or [event[0], event[1]] != [meta["event"]["kind"], meta["event"]["step"]] or changed != meta["changed"] or opened != meta["opened"]:
        return [f"报的事：推出来 {event}、拿起来 {changed}、张爪 {opened}"]
    T = event[1]
    close = lambda a, b, tol: np.shape(a) == np.shape(b) and bool((np.abs(np.asarray(a, float) - np.asarray(b, float)) <= tol).all())
    bad += [] if close(out["cmd"], z["action_cmd"], TINY) else ["实发的命令"]
    bad += [f"walk_{c}" for c in ("u", "a", "B", "w", "S") if not close(out[c], z[f"walk_{c}"], TINY)] + ([] if out["over"] == z["walk_over"].tolist() else ["walk_over"])
    bad += [f"again_{c}" for c in ("open", "new") if out[c] != z[f"again_{c}"].tolist()] + [f"again_{c}" for c in ("seen", "aim", "goal") if not close(out[c], z[f"again_{c}"], TINY)]
    bad += [f"rule_{c}" for c in ("in", "ok", "count") if [int(v) for v in out[c]] != z[f"rule_{c}"].astype(int).tolist()]
    F = np.concatenate([z["fed_hand"][:, :, :2], z["fed_things"][:, :, 0, :2], z["fed_things"][:, :, 3, :2]], -1)
    bad += [] if close(out["fed"], F, 1e-6) else ["喂给模型的"]
    if arm in ("pair", "ideal"):
        R, ks = reports(z, arm)[1], out["k"]
        bad += [] if ks == z["hand_k"].tolist() and out["held"] == z["hand_held"].tolist() else ["hand_k、hand_held"]
        bad += [] if [[x[2] for x in R[k]] for k in ks] == z["hand_of"].tolist() and [[x[3] for x in R[k]] for k in ks] == z["hand_kind"].tolist() else ["hand_of、hand_kind"]
        bad += [] if [ks[0] + 1, *(b - a for a, b in zip(ks, ks[1:]))] == z["hand_new"].tolist() else ["hand_new"]
        want = {k: np.tile(T_[k], (T + 1,) + (1,) * T_[k].ndim) for k in ("obj_pos", "obj_quat", "site_pos", "fixture_qpos")}
        want["obj_pos"][:, 0], want["obj_pos"][:, 3], want["obj_quat"][:, 0], want["obj_quat"][:, 3] = out["bowl"], out["plate"], out["qb"], out["qp"]
        bad += [f"交给中间层的 {k}" for k, v in want.items() if not close(1000 * v if k == "obj_pos" else v, 1000 * z[f"mid_{k}"] if k == "obj_pos" else z[f"mid_{k}"], 1e-6 if k == "obj_pos" else 1e-9 if k == "obj_quat" else 0)]
        bad += [] if close(1000 * np.array(out["plain"]), 1000 * z["mid_plain"], 1e-6) else ["规则乙看的那一份"]
    return bad


# ======================================================================
# 一局 → 一行
# ======================================================================
def tipped(q0, q):
    """开局朝上的那条轴离竖直几度。"""
    r = lambda v: (2 * (v[0] * v[2] - v[1] * v[3]), 2 * (v[1] * v[2] + v[0] * v[3]), 1 - 2 * (v[0] * v[0] + v[1] * v[1]))
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(r(q0), r(q)))))))


mm = lambda a, b: 1000 * math.hypot(a[0] - b[0], a[1] - b[1])
mm3 = lambda a, b: 1000 * math.dist(a, b)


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


def handled(z):
    """场景认的：真的拿起来、那以后头一次张爪、头一次合爪。"""
    g, X, W = z["action_cmd"][:, 6].tolist(), z["state_obj_pos"][:, 0, 2], z["state_gripper_qpos"]
    lift = next((n for n in range(1, len(g) + 1) if g[n - 1] > 0 and X[n] - X[0] > 0.03 and W[n][0] - W[n][1] >= 0.002), None)
    return lift, next((n for n in range((lift or len(g)) + 1, len(g) + 1) if g[n - 1] < 0), None), next((n for n, v in enumerate(g, 1) if v > 0), None)


def job(a):
    root, (batch, cell, arm, e) = a
    path = f"{batch}/steps/{cell}_{arm}_ep{e:03d}.npz"
    with np.load(Path(root) / path) as f:
        z = {k: f[k] for k in f.files if not k.startswith(("cap_", "contact_", "goal_", "pred_", "slide_"))}
    X, Q, meta = z["state_obj_pos"], z["state_obj_quat"], json.loads(str(z["meta"]))
    bad, m, out, event, changed, opened, lift, let, sees, let_ = [], None, None, None, None, None, None, None, arm in ("pair", "fed"), {}
    if sees:
        m, arrive = eyes(z)
        stay, let_ = let_go(path, z, m, eyes_differ(z, m, arrive))
        bad += stay
    none = [int(z[f"{w}_why"][0]) != 0 for w in WHAT] if arm == "pair" else [False, False]
    if any(none):                                                   # 第 0 份没看清：一步不动
        event = (f"没看到{THING[none.index(True)]}", 0)
        bad += [] if [meta["event"]["kind"], meta["event"]["step"]] == list(event) and len(X) == 1 and "action_cmd" not in z else ["报的事"]
    else:
        out, event, changed, opened = walk(z, arm)
        bad += walk_differ(z, arm, out, event, changed, opened)
        lift, let, shut = handled(z)
        bad += [] if [lift, let, shut] == [meta["lift"], meta["let"], meta["shut"]] else ["场景认的拿起来、张爪、合爪"]
    kind, T = event or ("没推出来", 0)
    r = {"path": path, "bad": bad, "steps": len(X) - 1, "frames": len(z["eye_a"]) if sees else 0, "batch": batch, "cell": cell, "arm": arm, "e": e, "T": T, "event": kind, "changed": changed, "lift": lift,
         "bump": any(mm3(X[-1][i], X[0][i]) >= 20 or tipped(Q[0][i], Q[-1][i]) >= 30 for i in (1, 2)), "won": False, "right": False, "wrong": "没放成", "at": None}
    if T:
        J = z["judge"].tolist()
        first = next((n for n in range(1, T + 1) if J[n - 1][0]), None)
        r |= {"won": first is not None, "first": first, "end": mm(X[-1][0], X[-1][3])}
        if kind == "放好了":
            good, still, free = J[T - 1][0], J[-1][0], not any(J[-1][1:])
            r |= {"at": T, "right": good and still and free, "off": mm(X[T][0], X[T][3]), "wrong": None if good and still and free else "报早了" if not good else "停住以后又不成立了" if not still else "手还碰着"}
        else:
            r["wrong"] = "误停" if kind.endswith("不见了") else "没报" if first else "没放成"
        r["door"] = next((n for n in range(1, (changed or T + 1)) if not out["open"][n - 1]), None)
        if lift is not None:
            d = X[lift][0] - z["state_eef_pos"][lift]
            r |= {"grab": (1000 * d[0], 1000 * d[1]), "paid": 1000 * math.hypot(*out["S"][min(lift, T) - 1])}
    if arm in ("pair", "ideal") and T:
        far = [mm3(out["bowl"][n], X[n][0]) for n in range(T + 1)]
        of = [reports(z, arm)[1][k][0][2] for k in out["k"]]
        r |= {"carry": [v for v, h in zip(far, out["held"]) if h], "free": [v for v, h in zip(far, out["held"]) if not h], "dish": [mm3(out["plate"][n], X[n][3]) for n in range(T + 1)], "early": sum(h and o < changed for h, o in zip(out["held"], of))}
    if sees:
        r |= {"memory": meta["last"]["memory"], "asks": sum(bool(m["bowl"]["looked"][n] or m["plate"]["looked"][n]) for n in range(1, T + 1)), "clear": [int(m[w]["why"][0]) == 0 for w in WHAT]}

        def seen(w, i, y):                                          # y：这一样的各列，自己重算的；例外的那一局另拿存下的走一遍
            kinds, real = y["why"].tolist(), z[f"{w}_real"]
            well, span = [kinds[n] == 0 for n in range(1, T + 1)], range(1, T + 1)
            gap = [mm3(y["pos"][n], real[n]) for n in span]
            true = [quat_mul(Q[n][i], quat_inv(Q[0][i])) for n in span]
            mine = [quat_of(y["turn"][n].astype(float)) if g else None for n, g in zip(span, well)]
            long, start = streak([not g for g in well])
            where = [0 if lift is None or n <= lift else 2 if let is not None and n >= let else 1 for n in span]
            pull = lambda k: [float(y[k][n + 1]) for n, g in enumerate(well) if g]
            return {"kinds": [kinds.count(j) for j in range(5)], "asks": int(y["looked"][1:].sum()), "gots": int(y["found"][1:].sum()), "errs": [v for v, g in zip(gap, well) if g], "row": streak([g and v > 10 for v, g in zip(gap, well)])[0], "lost": [long, None if start is None else start + 1], "where": [sum(not g and s == j for g, s in zip(well, where)) for j in range(3)],
                    "fit": pull("fit"), "unseen": pull("unseen"), "from": [sum(g and int(y["start"][n + 1]) == j for n, g in enumerate(well)) for j in range(3)], "gone": y["gone"].tolist(), "lean": [wedge(rotate(a, Z), rotate(b, Z)) for a, b in zip(mine, true) if a is not None], "spin": spun(true[-1]) if T else None, "drift": [abs((spun(a) - spun(b) + 180) % 360 - 180) for a, b in zip(mine, true) if a is not None]}
        r |= {w: seen(w, i, m[w]) for w, i in zip(WHAT, ROW)}
        if let_:                                                    # 放行了的：另给一份用存下的走的
            w = LET["what"]
            r |= {"let": let_, "kept": {w: seen(w, ROW[WHAT.index(w)], {k: z[f"{w}_{k}"] for k in m[w] if f"{w}_{k}" in z})}}
        if lift is not None:
            end = min(T, (let or T + 1) - 1)
            r["hold"] = [sum(int(m["bowl"]["why"][n]) == 0 for n in range(lift + 1, end + 1)), max(end - lift, 0)]
    if arm == "fed":                                                # 关一第 4 样：照没了的规矩重放
        ks, k, stop = [0], 0, None
        for n in range(1, T + 1):
            while k + 1 < len(arrive) and arrive[k + 1] <= n:
                k += 1
            ks.append(k)
        tail = [[next((j for j in range(k) if int(m[w]["why"][k - j]) == 0), k) for w in WHAT] for k in ks]
        for n in range(T, 0, -1):
            if max(tail[n]) >= 10 and (opened is None or n < opened):
                stop = [n, "碗不见了" if tail[n][0] >= 10 else "盘子不见了"]
        r |= {"stop": stop, "tail": [max(tail[n][i] for n in range(opened or T + 1)) for i in (0, 1)]}
    if batch.startswith("gone") and T:
        g, stay = z["action_cmd"][:, 6].tolist(), len(z["action_cmd"]) - T == 20
        if batch == "gone_bowl":
            clean = all(v <= 0 for v in g)
            r |= {"clean": clean, "stopped": kind == "碗不见了" and stay and clean}
        else:
            clean, both = lift is not None and all(v >= 0 for v in g[lift:]), bool(J[-1][1] and J[-1][2])
            r |= {"clean": clean, "both": both, "stopped": kind == "盘子不见了" and stay and both and clean}
    if batch == "time":                                             # 当场量的，从 0 排队
        t, late, ms = 0.0, 0, 1000 * z["eye_sec"]
        for n in range(1, len(ms)):
            t = max(t, 50 * n) + ms[n]
            late += t > 50 * int(arrive[n])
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
        sums = sums + np.array(s)[table].sum(1)
    order, unit = np.sort(sums).tolist(), Fraction(100, len(cells[0]) * k)
    at = lambda p: (lambda i, f: order[i] + f * (order[min(i + 1, len(order) - 1)] - order[i]))(int(p * (len(order) - 1)), p * (len(order) - 1) - int(p * (len(order) - 1)))
    up, down = sum(d > 0 for d in every), sum(d < 0 for d in every)
    both = min(Fraction(1), Fraction(2 * sum(math.comb(up + down, i) for i in range(min(up, down) + 1)), 2 ** (up + down))) if up + down else Fraction(1)
    return {"diff": said(Fraction(100 * sum(every), len(every))), "lo": said(Fraction(at(Fraction(25, 1000))) * unit), "hi": said(Fraction(at(Fraction(975, 1000))) * unit), "对": len(every), "多": up, "少": down, "McNemar": said(both)}


def about(Y, w):
    """一样东西在一堆局里。"""
    pull = lambda k: [v for r in Y for v in r[w][k]]
    errs, add = pull("errs"), lambda k: [sum(r[w][k][j] for r in Y) for j in range(len(Y[0][w][k]))]
    return {"张": sum(r["T"] for r in Y), "对上了": len(errs), "超过 10 毫米": sum(v > 10 for v in errs), "最长连着超过": max(r[w]["row"] for r in Y), "差": five(errs) | ({"99%": float(share_at(errs, 0.99))} if errs else {}), "状态": dict(zip(KIND, add("kinds"))), "最长连着没对上": max(r[w]["lost"][0] for r in Y), "没对上的在哪个阶段": dict(zip(PHASE, add("where"))),
            "对得上几成": five(pull("fit")), "没见过的占几成": five(pull("unseen")), "用了哪个起点": dict(zip(FROM, add("from"))), "去掉手的点": five(pull("gone")), "按名字重找": [sum(r[w]["asks"] for r in Y), sum(r[w]["gots"] for r in Y)], "歪差几度": five(pull("lean")), "绕竖轴真的转了": five([r[w]["spin"] for r in Y]), "绕竖轴量出来的飘了": five(pull("drift"))}


def plain(Y):
    T = [r for r in Y if r["event"] == "放好了"]
    return {"局": len(Y), "放成": sum(r["won"] for r in Y), "报了": len(T), "说对": sum(r["right"] for r in Y), "误停": [[r["e"], r["event"], r["T"]] for r in Y if r["event"].endswith("不见了")], "没动": [r["e"] for r in Y if r["T"] == 0], "没拿起来": [r["e"] for r in Y if r["lift"] is None], "碰倒别的": sum(r["bump"] for r in Y), "没说对": {k: sum(r["wrong"] == k for r in Y) for k in WRONG}, "放成了没报": sum(r["won"] and r["event"] != "放好了" for r in Y),
            "报在第几步": five([r["at"] for r in T]), "谓词头一次成立": five([r.get("first") for r in Y]), "碗最后离真盘子": five([r.get("end") for r in Y]), "去抓的门关在第几步": five([r.get("door") for r in Y]), "拿起来时一共多走了": five([r.get("paid") for r in Y])}


def numbers(rows):
    at = {(r["cell"], r["arm"], r["e"]): r for r in rows if r["batch"] == "main"}
    of = lambda c, w: [r for r in rows if (r["batch"], r["cell"], r["arm"]) == ("main", c, w)]
    table = np.random.default_rng(20280402).integers(0, 50, (10_000, 50))
    gap = lambda c, a, b, k: [(r["e"] % 50, int(r[k]) - int(at[c, b, r["e"]][k])) for r in of(c, a)]
    all5 = lambda a, b, k: band([gap(c, a, b, k) for c in CELLS], table)
    SIDES, SAYS = (("pair", "truth"), ("ideal", "truth"), ("pair", "ideal")), (("won", "放成"), ("right", "说对"), ("bump", "碰倒"))
    R = {"五条": {"一": all5("pair", "truth", "won"), "二": all5("pair", "truth", "right"), "四": all5("pair", "truth", "bump")}, "别的差": {}, "各支": {}}
    for a, b in SIDES:
        for k, say in SAYS:
            if (a, b) != ("pair", "truth"):
                R["别的差"][f"{say} {NAMES[a]} − {NAMES[b]}"] = all5(a, b, k)
            if k != "bump":
                R["别的差"] |= {f"{say} {NAMES[a]} − {NAMES[b]} {NAMES[c]}": band([gap(c, a, b, k)], table) for c in CELLS}
    hands = lambda Y: {"拿在手里": five([v for r in Y for v in r.get("carry", [])]), "不在手里": five([v for r in Y for v in r.get("free", [])])}
    for c in CELLS:
        for w in ("truth", "ideal", "pair"):
            Y = of(c, w)
            d = plain(Y)
            if w != "truth":
                both = [(r, at[c, "truth", r["e"]]) for r in Y if r["lift"] is not None and at[c, "truth", r["e"]]["lift"] is not None]
                d |= {"抓的地方和真值那支差": five([math.dist(r["grab"], q["grab"]) for r, q in both]), "比真值那支晚几步拿起来": five([r["lift"] - q["lift"] for r, q in both]), "中间层比真的晚几步认": five([r["changed"] - r["lift"] for r in Y if None not in (r["changed"], r["lift"])]), "手上的碗": hands(Y), "手上的盘子": five([v for r in Y for v in r.get("dish", [])]), "从拿起来以前的那一张搬的步": sum(r.get("early", 0) for r in Y)}
            if w == "pair":
                d |= {t: about(Y, v) for t, v in zip(THING, WHAT)} | {"显存最多": five([r["memory"] / 1048576 for r in Y]), "一局里找过几张": five([r["asks"] for r in Y])}
            R["各支"][f"{NAMES[c]} {NAMES[w]}"] = d
    every = {w: [r for c in CELLS for r in of(c, w)] for w in ("truth", "ideal", "pair")}
    R["五格合起来"] = {NAMES[w]: {"局": len(Y), "放成": sum(r["won"] for r in Y), "报了": sum(r["event"] == "放好了" for r in Y), "说对": sum(r["right"] for r in Y), "碰倒别的": sum(r["bump"] for r in Y)} for w, Y in every.items()}
    new = every["pair"]
    R["看图五格"] = plain(new) | {t: about(new, v) for t, v in zip(THING, WHAT)} | {"手上的碗": hands(new), "从拿起来以前的那一张搬的步": sum(r.get("early", 0) for r in new), "显存最多": five([r["memory"] / 1048576 for r in new])}
    R["丢和救"] = {f"{say} {NAMES[a]} − {NAMES[b]}": {"救": [[c, r["e"]] for c in CELLS for r in of(c, a) if r[k] and not at[c, b, r["e"]][k]], "丢": [[c, r["e"]] for c in CELLS for r in of(c, a) if at[c, b, r["e"]][k] and not r[k]]} for a, b in SIDES for k, say in SAYS[:2]}
    R["半路没了"], R["一开始就没有"] = {}, {}
    for t, w in zip(THING, WHAT):
        G = [r for r in rows if r["batch"] == f"gone_{w}"]
        R["半路没了"][t] = {"局": len(G), "报放好了": sum(r["event"] == "放好了" for r in G), "停对": sum(bool(r.get("stopped")) for r in G), "没拿起来": sum(r["lift"] is None for r in G), "逐局": [[r["e"], r["lift"], r["event"], r["T"], r.get("clean"), r.get("both"), bool(r.get("stopped"))] for r in G]}
        R["一开始就没有"][t] = [[r["e"], r["event"], r["T"]] for r in rows if r["batch"] == f"none_{w}"]
    R["报错的"] = [[c, w, r["e"], r["at"], round(r["off"], 3), r["wrong"]] for c in CELLS for w in ("truth", "ideal", "pair") for r in of(c, w) if r["event"] == "放好了" and not r["right"]]
    told, right = R["五格合起来"]["看图"]["报了"], R["五格合起来"]["看图"]["说对"]
    second = [told > 0 and 100 * right >= 95 * told, right >= 450, Fraction(R["五条"]["二"]["lo"]) > -5]
    third = [[n > 0 and 1000 * over <= n, n > 0 and row < 5] for t in THING for n, over, row in ((R["看图五格"][t]["对上了"], R["看图五格"][t]["超过 10 毫米"], R["看图五格"][t]["最长连着超过"]),)]
    fifth = [R["半路没了"][t]["报放好了"] == 0 and R["半路没了"][t]["停对"] >= 38 for t in THING]
    V = {"一": Fraction(R["五条"]["一"]["lo"]) > -5, "二": all(second), "二 分": second, "三": all(map(all, third)), "三 分": third, "四": Fraction(R["五条"]["四"]["hi"]) < 2, "五": all(fifth), "五 分": fifth}
    R["判"] = V | {"都过": all(V[k] for k in "一二三四五")}
    return R


def first_gate(rows):
    """关一的六样，只要真值、完美的眼睛、喂真值、计时那几批。"""
    F, M, late = [r for r in rows if r["arm"] == "fed"], {(r["cell"], r["arm"], r["e"]): r for r in rows if r["batch"] == "main"}, [sum(v) for v in zip(*(r["behind"] for r in rows if "behind" in r))]
    table = np.random.default_rng(20280402).integers(0, 50, (10_000, 50))
    gap = lambda k: band([[(e % 50, int(M[c, "ideal", e][k]) - int(M[c, "truth", e][k])) for e in range(800, 900)] for c in CELLS], table)
    clear, hold, C = sum(all(r["clear"]) for r in F), [sum(v) for v in zip(*(r["hold"] for r in F if "hold" in r))], {"放成": gap("won"), "说对": gap("right")}
    far = {t: {"超过": sum(v > 10 for r in F for v in r[w]["errs"]), "对上了": sum(len(r[w]["errs"]) for r in F)} for t, w in zip(THING, WHAT)}
    stops = [[r["cell"], r["e"], *r["stop"]] for r in F if r["stop"]]
    ends = {t: {str(k): v for k, v in sorted(Counter(r["tail"][i] for r in F).items())} for i, t in enumerate(THING)}
    return [["两样开局都看清", clear >= 99, {"看清": clear, "局": len(F)}], ["对上了的里，离真的超过 10 毫米的", all(v["对上了"] > 0 and 100 * v["超过"] <= v["对上了"] for v in far.values()), far], ["碗拿在手里时，对上了的", hold[1] > 0 and 10 * hold[0] >= 9 * hold[1], {"对上了": hold[0], "张": hold[1], "没拿起来": [[r["cell"], r["e"]] for r in F if "hold" not in r]}],
            ["照存下的报告重放，会停错的", len(stops) <= 1, {"会停错": stops, "局": len(F), "末尾最长连着几份没对上": ends}], ["计时，晚于钟的", late[1] > 0 and 100 * late[0] <= late[1], {"晚": late[0], "张": late[1]}], ["完美的眼睛 − 真值，放成、说对", all(Fraction(v["lo"]) > -5 for v in C.values()), C]]


def places(root):
    """三张表，从存下的示教那 48 张重算：圈、圈里的深度、手 → o；那一刻的状态 → 原点、朝向、别的东西。朝向的平均用幂迭代。"""
    c, Q, rest, names = {w: [] for w in WHAT}, [], {k: [] for k in ("obj_pos", "site_pos", "fixture_qpos")}, []
    for p in sorted((Path(root) / "ref/steps").glob("demo_*.npz")):
        with np.load(p) as f:
            z = dict(f)
        cam = z["cam_pos"], z["cam_mat"], float(z["cam_fovy"])
        for w, i in zip(WHAT, ROW):
            ring = np.unpackbits(z[f"{w}_ring"][0]).reshape(SIZE, SIZE).astype(bool)
            q = cloud(ring, z[f"{w}_inside"], cam, np.r_[z["state_eef_pos"], z["state_eef_quat"], z["state_gripper_qpos"]])[0]
            c[w].append(1000 * z["flat"][10 + 7 * i:13 + 7 * i] - q.mean(0))
        Q.append(z["state_obj_quat"])
        for k in rest:
            rest[k].append(z[f"state_{k}"])
        names.append(p.stem)
    Q, mean = np.array(Q), []
    for i in range(4):
        M, v = Q[:, i].T @ Q[:, i], Q[0, i].copy()
        for _ in range(200):
            v = M @ v
            v = v / math.sqrt(v @ v)
        mean.append((v if (Q[:, i] @ v).sum() >= 0 else -v).tolist())
    return {"条": names, "c": [np.mean(c[w], 0).tolist() for w in WHAT], "散": [np.std(c[w], 0).tolist() for w in WHAT], "Q0": [mean[0], mean[3]], "obj_quat": mean, **{k: np.mean(v, 0).tolist() for k, v in rest.items()}}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--tables", required=True)
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--only")
    p.add_argument("--places", action="store_true")
    a = p.parse_args()
    tables(a.tables)
    if a.places:
        print(json.dumps(places(a.root), ensure_ascii=False))
        raise SystemExit
    want = [tuple(x) for x in json.loads(Path(a.only).read_text())] if a.only else todo()
    with Pool(a.jobs) as pool:
        rows = pool.map(job, [(a.root, x) for x in want], chunksize=2)
    let, kept = [[r["path"], r["let"]] for r in rows if "let" in r], [r | r.get("kept", {}) for r in rows]
    late, arms = [r["behind"] for r in rows if "behind" in r], {(r["batch"], r["arm"]) for r in rows}
    print(json.dumps({"逐步": {"局": len(rows), "步": sum(r["steps"] for r in rows), "张": sum(r["frames"] for r in rows), "不同": [[r["path"], r["bad"]] for r in rows if r["bad"]]}, "晚于钟": [sum(x) for x in zip(*late)], "关一": first_gate(rows) if {("main", "ideal"), ("check", "fed"), ("time", "pair")} <= arms else None, "数": None if a.only else numbers(rows), "放行": let, "用存下的": numbers(kept) if let and not a.only else None}, ensure_ascii=False))
