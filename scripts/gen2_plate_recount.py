"""看图认盘子（V）的另一份复算：只用 numpy 和标准库，不导入 cerebel，不看报表那边怎么写。

    python scripts/gen2_plate_recount.py runs/gen2_plate [--jobs 14] [--only 清单.json]

从存下的原始东西（没收过的圈、圈里的深度、存在分数、找到没有、框、耗时、标定）逐帧重算：收过的点数、位置、面积、历史最大和它是哪一帧来的、新鲜没有、为什么、什么时候找、手上的数是哪一帧的；
再从旧记录重算主窗，数出每一局、三条判据和报表里的数。位置、面积差不到 1e-6 毫米（平方毫米），整数和真假要完全一样。→ 标准输出一份 JSON：{"逐帧": 核了多少、哪里不同, "数": …}。
"""
import argparse
import json
import math
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SIZE, NEED, SHARE, GAP, OLDEST, LINE = 512, 200, 0.8, 10, 4, 0.010
NAMES = {"here": "原位", "moved": "开局就挪", "slide": "拿起才滑", "none": "没有盘子", "gone": "拿走又放回"}
TIER = {"name": "名字档", "true": "圈好档"}
WHERE = ("盘子", "碗", "奶酪", "酒瓶", "柜子", "炉子", "酒架", "机器人", "桌子", "别的")
REASON = ("新鲜", "没找到", "不在了", "点太少", "挡住了")
CELLS = ("here", "moved", "slide")


def old_of(cell, e):
    return f"runs/gen2_again/main/steps/carry00_again_i09_ep{e:03d}.npz" if cell == "slide" else f"runs/gen2_walk/walk/steps/{'goal' if cell == 'moved' else 'here'}_walk_i09_ep{e:03d}.npz"


def todo():
    ids = [e for e in range(150) if e % 50 > 9]
    dev = [*range(10), *range(50, 60)]
    out = [("dev", "dev", c, t, e) for c in CELLS for t in ("gdino", "owl", "true") for e in dev] + [("dev", "dev", "none", t, e) for t in ("gdino", "owl") for e in dev]
    out += [(t, "main", c, t, e) for t in ("name", "true") for c in CELLS for e in ids if not (c == "moved" and e == 80)]
    return out + [("none", "none", "none", "name", e) for e in range(10, 50)] + [("gone", "gone", "gone", "name", e) for e in range(60, 100)]


def neighbours(m):
    """九个格子全在才留：先横着数三格，再竖着数三格。边上缺一格，自然不够。"""
    m = m.astype(np.int8)
    side = m.copy()
    side[:, 1:] += m[:, :-1]
    side[:, :-1] += m[:, 1:]
    whole = side.copy()
    whole[1:] += side[:-1]
    whole[:-1] += side[1:]
    return whole == 9


def spot_of(ring, deep, cam):
    """→ (平均点, 点数, 面积)。圈里的深度按行优先排好；收过以后只取留下的那些。"""
    keep = neighbours(ring)
    d = deep[keep[ring]].astype(np.float64)
    n = len(d)
    if n == 0:
        return np.full(3, np.nan), 0, 0.0
    v, u = np.nonzero(keep)
    pos, mat, fovy = cam
    f = (SIZE / 2) / math.tan(math.radians(fovy) / 2)
    x, y = (u + 0.5 - SIZE / 2) / f * d, (SIZE / 2 - v - 0.5) / f * d      # 相机系：右、上；前方是 d
    return np.array([pos[k] + mat[k, 0] * x.mean() + mat[k, 1] * y.mean() - mat[k, 2] * d.mean() for k in range(3)]), n, float(np.square(d).sum() / f / f)


def frames(z, ring_tier):
    """逐帧重算 → 各列。ring_tier：圈好档，不找。"""
    T, cam = len(z["ring"]), (z["cam_pos"], z["cam_mat"], float(z["cam_fovy"]))
    cut = np.concatenate([[0], np.cumsum(z["inside_n"])])
    have, top, top_at, fresh_at, asked_at, hold = ring_tier, 0.0, -1, -1, -1, np.full(3, np.nan)
    rows = []
    for k in range(T):
        ask = not ring_tier and (k == 0 or ((fresh_at == -1 or k - fresh_at >= GAP) and k - asked_at >= GAP))
        if ask:
            asked_at = k
        got = ask and bool(np.isfinite(z["box"][k]).all())
        have = have or got
        ring = np.unpackbits(z["ring"][k]).reshape(SIZE, SIZE).astype(bool)
        deep = np.resize(z["inside"][cut[k]:cut[k + 1]], ring.sum())      # 点数对不上的，另记一列，接着算
        p, n, area = spot_of(ring, deep, cam)
        s = float(z["score"][k])
        there = have and s > 0
        if there and n >= NEED and area > top:
            top, top_at = area, k
        why = 1 if not have else 2 if not there else 3 if n < NEED else 4 if area < SHARE * top else 0
        if why == 0:
            fresh_at, hold = k, p
        rows.append((k, ask, got, n, area, top, top_at, why, fresh_at, hold, p, int(ring.sum())))
    names = ("n", "looked", "found", "count", "area", "big", "big_of", "why", "of", "pos", "spot", "inside_n")
    return {a: np.array(b) for a, b in zip(names, zip(*rows))} | {"fresh": np.array([r[7] == 0 for r in rows])}


def compare(z, mine):
    """→ [哪一列不同]。位置差不到 1e-6 毫米；面积、最大的换成平方毫米也一样；整数、真假完全一样。"""
    bad = []
    for k in ("n", "looked", "found", "count", "big_of", "why", "of", "fresh", "inside_n"):
        if not np.array_equal(z[k].astype(np.int64), mine[k].astype(np.int64)):
            bad.append(k)
    for k, unit in (("pos", 1e3), ("spot", 1e3), ("area", 1e6), ("big", 1e6)):
        a, b = z[k] * unit, mine[k] * unit
        if not np.array_equal(np.isnan(a), np.isnan(b)) or not (np.abs(a - b)[~np.isnan(a)] < 1e-6).all():
            bad.append(k)
    if not np.array_equal(np.isnan(z["score"]), mine["why"] == 1):   # 没有会话才没有分
        bad.append("score")
    return bad


def carry(o, over, c, see):
    """P 拿着走的规矩，另写：认的（三维，没认过是 None）、门。→ (最后认的, 门开着几步)。"""
    known, shut, opened = None, False, 0
    for n in range(c, len(o)):
        now, hand, let = see(n), o[n][0], over[n - 1] > 0
        if known is None and now is not None and (n == c or not (shut or let)):
            known = now
            shut = shut or let or math.dist(hand, now) < 0.1
        elif known is None:
            shut = shut or let
        else:
            shut = shut or let or math.dist(hand, known if now is None else now) < 0.1
            if not shut and now is not None and math.hypot(now[0] - known[0], now[1] - known[1]) > 0.001:
                known = now
        opened += not shut
    return known, opened


def mid(v, q):
    """线性插值的分位数。"""
    v = sorted(v)
    at = (len(v) - 1) * q
    lo = math.floor(at)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (at - lo)


def three(v):
    return {"个": len(v)} | ({"中位": mid(v, 0.5), "95%": mid(v, 0.95), "最大": max(v)} if len(v) else {})


def job(a):
    root, (part, folder, cell, tier, e) = a
    path = f"{folder}/steps/{cell}_{tier}_ep{e:03d}.npz"
    with np.load(Path(root) / path) as f:
        z = {k: f[k] for k in f.files if k not in ("things", "flat", "rgb_sha", "depth_sha")}
    meta = json.loads(str(z["meta"]))
    m = frames(z, tier == "true")
    bad, T = compare(z, m), len(m["n"])
    real, fresh, of, pos = z["plate"], m["fresh"], m["of"], m["pos"]
    dist = [math.hypot(pos[n][0] - real[n][0], pos[n][1] - real[n][1]) for n in range(T)]      # 米
    live = m["why"] != 1
    r = {"part": part, "cell": cell, "tier": tier, "e": e, "T": T, "path": path, "bad": bad, "why": Counter(m["why"].tolist()), "fresh": int(fresh.sum()), "ask": int(m["looked"][1:].sum()), "got": int(m["found"][1:].sum()),
         "sec": z["sec"].tolist(), "usual": [bool(live[n] and not m["looked"][n] and n > 0) for n in range(T)], "asked": m["looked"].tolist(), "on": z["ring_on"][fresh].sum(0).tolist()}
    came, t, most = [0.05 * n for n in range(T)], 0.0, 0            # 积压
    for n in range(T):
        t = max(t, came[n]) + r["sec"][n]
        most = max(most, sum(c <= t for c in came) - n - 1)
    r["pile"] = most
    if tier != "true":
        on = z["box_on"][0]
        r["one"] = (float(on[0]) if m["found"][0] else 0.0, "没有框" if not m["found"][0] else WHERE[int(np.argmax(on))] if on.max() > 0 else "什么都不是")
    lapse, seen = Counter(), {}
    for n in np.flatnonzero(~fresh):
        k = int(m["big_of"][n])
        if k >= 0 and k not in seen:
            a, b = (np.unpackbits(z[w][k]).astype(bool) for w in ("ring", "truth"))
            seen[k] = (a & b).sum() / max((a | b).sum(), 1)
        lapse["没建立" if k < 0 else "对得上" if seen[k] >= 0.5 else "对不上"] += 1
    r["lapse"] = lapse
    if cell in CELLS:
        with np.load(old_of(cell, e)) as f:
            o, over, c = f["state_obj_pos"], f["walk_over"], json.loads(str(f["meta"]))["walk"]["changed"]
        end, opened = carry(o, over, c, lambda n: o[n][3])
        last = c + max(0, opened - 1)
        kinds = [1 if of[n] < 0 else 2 if n - of[n] > OLDEST else 0 if dist[n] <= LINE else 3 for n in range(c, last + 1)]
        spans = {"以前": range(c), "主窗": range(c, last + 1), "以后": range(last + 1, T)}
        r |= {"c": c, "last": last, "kinds": kinds, "near": sum(k == 0 and dist[n] <= 0.005 for k, n in zip(kinds, range(c, last + 1))), "off": {w: [1000 * dist[n] for n in s if fresh[n]] for w, s in spans.items()}, "many": {w: len(s) for w, s in spans.items()}}
        r["high"] = [1000 * (pos[n][2] - real[n][2]) for n in spans["主窗"] if fresh[n]]
        cam, r["plane"] = (z["cam_pos"], z["cam_mat"], float(z["cam_fovy"])), []
        for n in spans["主窗"]:
            if fresh[n]:
                v, u = np.nonzero(neighbours(np.unpackbits(z["ring"][n]).reshape(SIZE, SIZE).astype(bool)))
                f = (SIZE / 2) / math.tan(math.radians(cam[2]) / 2)
                ray = cam[1] @ np.array([(u.mean() + 0.5 - SIZE / 2) / f, (SIZE / 2 - v.mean() - 0.5) / f, -1.0])
                hit = cam[0] + ray * (meta["table"] - cam[0][2]) / ray[2]
                r["plane"].append(1000 * math.hypot(hit[0] - real[n][0], hit[1] - real[n][1]))

        def seen_by(lag):
            return lambda n: (pos[max(n - lag, 0)] if of[max(n - lag, 0)] >= 0 and max(n - lag, 0) - of[max(n - lag, 0)] <= OLDEST else None)
        r["late"] = {}
        for who, make in (("眼睛", seen_by), ("真值", lambda lag: lambda n: o[max(n - lag, 0)][3])):
            ends = [carry(o, over, c, make(lag))[0] for lag in range(5)]
            r["late"][who] = [None if p is None else 1000 * math.hypot(p[0] - end[0], p[1] - end[1]) for p in ends]
    if cell == "gone":
        back = [n for n in range(25, 45) if fresh[n]]
        r |= {"early": any(fresh[n] and dist[n] <= LINE for n in range(5)), "grace": int(sum(fresh[n] for n in (5, 6))), "quiet": not any(fresh[n] for n in range(7, 25)), "at": back[0] if back else None, "right": bool(back) and dist[back[0]] <= LINE, "far": 1000 * dist[back[0]] if back else None}
    return r


def numbers(rows):
    """照报表的样子排好，一个一个能对上。"""
    at = lambda p, c: [r for r in rows if r["part"] == p and r["cell"] == c]
    R, cat = {"三格": {}}, lambda X, f: [v for r in X for v in f(r)]
    for t in ("name", "true"):
        for c in CELLS:
            X = at(t, c)
            ks = cat(X, lambda r: r["kinds"])
            d = {"局": len(X), "看准": sum(not any(r["kinds"]) for r in X), "步": len(ks), "步 几种": dict(zip(("对", "没有数", "过期", "差太多"), (ks.count(i) for i in range(4)))), "局 几种": dict(zip(("没有数", "过期", "差太多"), (sum(i in r["kinds"] for r in X) for i in (1, 2, 3)))), "没看准": [r["e"] for r in X if any(r["kinds"])], "5 毫米以内的步": sum(r["near"] for r in X)}
            for w in ("主窗", "以前", "以后"):
                v = cat(X, lambda r: r["off"][w])
                d[f"新鲜 {w}"] = three(v) | {"帧": sum(r["many"][w] for r in X), "5 毫米以内": sum(a <= 5 for a in v)}
            h = cat(X, lambda r: r["high"])
            d["高度差"] = {"个": len(h)} | ({"中位": mid(h, 0.5), "最低": min(h), "最高": max(h)} if h else {})
            d["不用深度"] = three(cat(X, lambda r: r["plane"]))
            d["晚"] = {w: [three(v := [r["late"][w][k] for r in X if r["late"][w][k] is not None]) | {"10 毫米以内": sum(a <= 10 for a in v), "没认到": len(X) - len(v)} for k in range(5)] for w in ("眼睛", "真值")}
            R["三格"][f"{TIER[t]} {NAMES[c]}"] = d
    named = [r for c in CELLS for r in at("name", c)]
    once, wrong = [r for r in named if r["cell"] != "slide"], [r for r in named if r["one"][0] < 0.5]
    R["第一帧"] = {"认对 局": len(named) - len(wrong), "局": len(named), "认对 份": sum(r["one"][0] >= 0.5 for r in once), "份": len(once), "认错成了": dict(Counter(r["one"][1] for r in wrong)), "认错的": [[r["cell"], r["e"]] for r in wrong], "交并比": {"最小": min((r["one"][0] for r in named), default=None), "中位": mid([r["one"][0] for r in named], 0.5) if named else None}}
    R["重找"] = {NAMES[c]: {"找": sum(r["ask"] for r in at(p, c)), "找到": sum(r["got"] for r in at(p, c)), "有重找的局": sum(r["ask"] > 0 for r in at(p, c))} for p, c in (("name", "here"), ("name", "moved"), ("name", "slide"), ("none", "none"), ("gone", "gone"))}
    ms = [1000 * s for r in named for s in r["sec"]]
    usual = [1000 * s for r in named for s, u in zip(r["sec"], r["usual"]) if u]
    R["耗时"] = {"常规跟踪": three(usual), "不超过线的": sum(v <= 50 for v in usual), "全部": three(ms) | ({"平均": math.fsum(ms) / len(ms)} if ms else {}), "第一帧": three([1000 * r["sec"][0] for r in named]), "重找": three([1000 * s for r in named for n, s in enumerate(r["sec"]) if n and r["asked"][n]]), "最多积压": max((r["pile"] for r in named), default=0), "积压过的局": sum(r["pile"] > 0 for r in named)}
    N, G = at("none", "none"), at("gone", "gone")
    R["没有盘子"] = {"局": len(N), "干净": sum(r["fresh"] == 0 for r in N), "误报": [[r["e"], r["fresh"]] for r in N if r["fresh"]]}
    R["拿走又放回"] = {"局": len(G), "拿走时干净": sum(r["quiet"] for r in G), "放回后头一次就对": sum(r["right"] for r in G), "三样都做到": sum(r["early"] and r["quiet"] and r["right"] for r in G), "第 0～4 帧看对过": sum(r["early"] for r in G), "逐局": [[r["e"], r["early"], r["grace"], r["quiet"], r["at"], None if r["far"] is None else round(r["far"], 3), r["right"]] for r in G]}
    R["没量到的帧"], R["圈落在"] = {}, {}
    for p, t, c in (*((t, t, c) for t in ("name", "true") for c in CELLS), ("none", "name", "none"), ("gone", "name", "gone")):
        X, key = at(p, c), f"{TIER[t]} {NAMES[c]}"
        R["没量到的帧"][key] = {k: sum(r["lapse"][k] for r in X) for k in ("没建立", "对得上", "对不上")} | {w: sum(r["why"][i] for r in X) for i, w in enumerate(REASON)}
        if X:
            R["圈落在"][key] = {w: sum(r["on"][i] for r in X) for i, w in enumerate(WHERE)}
    R["关门以后新鲜"] = {TIER[t]: [sum(len(r["off"]["以后"]) for c in CELLS for r in at(t, c)), sum(r["many"]["以后"] for c in CELLS for r in at(t, c))] for t in ("name", "true")}
    ok = {t: all(R["三格"][f"{TIER[t]} {NAMES[c]}"]["看准"] >= 114 for c in CELLS) for t in ("name", "true")}
    two = len(usual) > 0 and R["耗时"]["不超过线的"] / len(usual) >= 0.95
    third = R["没有盘子"]["干净"] >= 38 and R["拿走又放回"]["拿走时干净"] >= 38 and R["拿走又放回"]["放回后头一次就对"] >= 36
    go = {(True, True, True): "都过", (True, False, True): "二", (True, True, False): "三", (True, False, False): "二三"}.get((ok["name"], two, third)) or ("一圈好过" if ok["true"] else "一圈好没过")
    R["判"] = {"一": ok["name"], "二": two, "三": third, "圈好档照一": ok["true"], "走": go}
    return R


def dev(rows):
    D = [r for r in rows if r["part"] == "dev"]
    return {f: {"认错": sum(r["one"][0] < 0.5 for r in D if r["tier"] == f and r["cell"] in ("here", "moved")), "误报": sum(r["fresh"] > 0 for r in D if r["tier"] == f and r["cell"] == "none")} for f in ("gdino", "owl")}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--only")
    a = p.parse_args()
    want = [tuple(x) for x in json.loads(Path(a.only).read_text())] if a.only else todo()
    with Pool(a.jobs) as pool:
        rows = pool.map(job, [(a.root, x) for x in want], chunksize=2)
    steps = {f"{r['cell']}": [] for r in rows}
    for r in rows:
        if r["part"] == "name":
            steps[r["cell"]].append([r["e"], r["c"], r["last"]])
    print(json.dumps({"逐帧": {"局": len(rows), "帧": sum(r["T"] for r in rows), "不同": [[r["path"], r["bad"]] for r in rows if r["bad"]]}, "主窗": steps, "数": numbers(rows), "开发": dev(rows)}, ensure_ascii=False))
