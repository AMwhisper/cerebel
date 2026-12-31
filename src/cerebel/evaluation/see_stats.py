"""照眼睛走（W）· 核对和报表这边（设计见 docs/gen2/see.md 第 6～8 节和登记）。只用 numpy 与标准库，不载入接线、眼睛、中间层和跑批那份数：清单、门槛都从设计原文和登记里读。

    num = rules()                                   # 写死的数，从文档里读
    X = registered()                                # 清单：每一项是哪一批、哪一格、哪一支、几号，该在哪个文件，对照是哪一份旧记录
    bad, many = audit(rec, x, num)                  # 一局：来源、收到的状态、送给眼睛的、接触、镜像……，遇到不对的不提前返回
    r = brief(rec, x, num)                          # 一局数成一行
    R = report(rows, num)                           # 全部的数；R["判"] 是五条判据和该走哪一步，只给结论，不打开任何东西
"""
import hashlib
import json
import re
from collections import Counter
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np

DOC = Path(__file__).resolve().parents[3] / "docs/gen2/see.md"
SHA, BYTES, TITLE = "f57c95e244abbcd8948da0fcf924ff51026c2e344951ea10031f5c0133748e1a", 17395, "# 照眼睛走（W）· 设计第 3 稿"
CELLS = ("here", "moved", "slide")
TRUTH, SEE, TWICE, LATE, FED = "truth", "see", "twice", "late", "fed"
SAY = {"here": "原位", "moved": "开局就挪", "slide": "拿起才滑", "truth": "真值", "see": "看图", "twice": "补偿只算两次", "late": "再晚两步", "fed": "喂真值"}
PLACED, VANISHED, UNSEEN, SILENT = "放好了", "盘子不见了", "没看到盘子", "没报"
KIND = ("新鲜", "没找到", "不在了", "点太少", "对不上", "相容")
WHY = ("误停", "没放成", "没报", "报早了", "停住以后又不成立了", "手还碰着")      # 没说对的，一局只归一类，照这个次序
BOWL, PLATE, OTHERS = 0, 3, (1, 2)                                  # 在 state_obj_pos 里第几行；别的 = 奶酪、酒瓶
KEYS = ("eef_pos", "eef_quat", "fixture_qpos", "gripper_qpos", "obj_pos", "obj_quat", "site_pos")
STARTS, DRAWS, SEED_DRAW, BUMP_MM, BUMP_DEG = 50, 10_000, 20271231, 20.0, 30.0
ENDS = Fraction(1, 40), Fraction(39, 40)
LIMIT, STAY = 300, 20


# ======================================================================
# 写死的数和清单：从文档里读
# ======================================================================
def text():
    return DOC.read_text()


def design():
    raw = DOC.read_bytes()
    a = raw.index(TITLE.encode())
    return raw[a:a + BYTES]


def pick(pattern, where, kind=float):
    m = re.findall(pattern, where)
    if len(set(m)) != 1:
        raise ValueError(f"文档里 {pattern} 认出了 {m}")
    return kind(m[0]) if not isinstance(m[0], tuple) else tuple(map(kind, m[0]))


minus = lambda x: float(x.replace("−", "-").replace("+", ""))


class Rules:
    def __init__(self):
        d, t = design().decode(), text()
        self.beat, self.plain, self.search = pick(r"以后每 (\d+) 毫秒来一张，平常的算 (\d+) 毫秒，按名字找的算 (\d+) 毫秒", d, int)
        self.slow = pick(r"再晚两步：每张晚 (\d+) 毫秒才送到", d, int)
        self.same = pick(r"看得见的点至少 (\d+)% 落在脚印里；", d, int) / 100
        self.grid = pick(r"(\d) 毫米的格子（向下取整），3×3 闭一次、再膨胀两次", d) / 1000
        self.near = pick(r"碗离手上的盘子水平 < (\d) 厘米", d) / 100
        self.hold = pick(r"连着 (\d+) 步成立，而且当步有新报告到", d, int)
        self.lost = pick(r"最后连着 (\d+) 份都是“不在了”", d, int)
        self.stay = pick(r"报完立刻停住 (\d+) 步", d, int)
        self.limit = pick(r"(\d+) 个任务步还没报", d, int)
        self.lines = {"一": pick(r"\| 一、放得成 .*?下界 > (−\d+) 个百分点", d, minus), "二": pick(r"\| 二、滑开.*?下界 > (\+\d+) \|", d, minus), "四": pick(r"\| 四、碰倒别的 .*?上界 < (\+\d+) \|", d, minus)}
        share, self.many, self.of, self.lines["三"] = re.search(r"至少 (\d+)%（一次都没报算没过）；至少 (\d+)/(\d+)；下界 > (−\d+)。三样都要", d).groups()
        self.share, self.many, self.of, self.lines["三"] = Fraction(int(share), 100), int(self.many), int(self.of), minus(self.lines["三"])
        self.stop = pick(r"没有张过爪的至少 (\d+) 局", d, int)
        self.behind = Fraction(pick(r"不超过第 0 张以后全部张数的 (\d)%", d, int), 100)
        self.z = pick(r"Z = (0\.\d{10,})，Q 是", t)
        self.under = pick(r"桌子底下 \((0\.\d+), (\d)\)，贴着地面", t)
        self.names, self.target = ["black bowl", "cream cheese", "wine bottle", "plate", "stove", "cabinet", "wine rack"], "plate"
        assert (self.stay, self.limit, self.of, self.grid) == (STAY, LIMIT, 600, 0.002) and "default_rng(20271231)" in d


_RULES = None


def rules():
    global _RULES
    _RULES = _RULES or Rules()
    return _RULES


def old_of(cell, arm, e):
    """看真值的几支对哪一份旧记录。"""
    if cell == "slide":
        return f"runs/gen2_again/main/steps/carry00_{'walk' if arm == TWICE else 'again'}_i09_ep{e:03d}.npz"
    return f"runs/gen2_walk/walk/steps/{'goal' if cell == 'moved' else 'here'}_walk_i09_ep{e:03d}.npz"


def registered():
    """照登记 a 的原文推 → [{batch, cell, arm, episode, path, old}]。old：该逐位对的旧记录，没有的是 None。"""
    t, span = text(), lambda s: list(range(int(s[0]), int(s[1]) + 1))
    main = span(re.search(r"main：编号 (\d+)～(\d+)。here、moved、slide 的 truth、see，1,200；slide 的 twice、late，400", t).groups())
    gone, none = (span(re.search(p, t).groups()) for p in (r"gone：here 的 see，(\d+)～(\d+)，40", r"none：here 的 see，(\d+)～(\d+)，10"))
    m = re.search(r"check：三格的 fed，(\d+)～(\d+)，30；slide 的 twice，(\d+)～(\d+)，10。time：here 的 see，(\d+)～(\d+)，单进程，10", t).groups()
    fed, twice, time = span(m[:2]), span(m[2:4]), span(m[4:])
    out = [("main", c, w, e) for c in CELLS for w in (TRUTH, SEE) for e in main] + [("main", "slide", w, e) for w in (TWICE, LATE) for e in main]
    out += [("gone", "here", SEE, e) for e in gone] + [("none", "here", SEE, e) for e in none] + [("check", c, FED, e) for c in CELLS for e in fed] + [("check", "slide", TWICE, e) for e in twice] + [("time", "here", SEE, e) for e in time]
    compared = lambda b, w, e: b == "main" and w == TRUTH or b == "check" and w == TWICE
    return [{"batch": b, "cell": c, "arm": w, "episode": e, "path": f"{b}/steps/{c}_{w}_ep{e:03d}.npz", "old": old_of(c, w, e) if compared(b, w, e) else None} for b, c, w, e in out]


def sha_of(b):
    return hashlib.sha256(b).hexdigest()


def digest(*parts):
    return sha_of(b"".join(np.ascontiguousarray(p).tobytes() for p in parts))[:16]


def load(path):
    with np.load(path) as z:
        return {k: json.loads(str(z[k])) if k == "meta" else z[k] for k in z.files}


# ======================================================================
# 一局：核对
# ======================================================================
active = lambda rec: rec["meta"]["event"]["step"]                   # 报的那一步，没报的是最后一步；停住的不算


def as_old(rec, old):
    """第 2 条：到两边先结束的那一步（含），整份状态、实发的命令、策略给的命令、采样的步、随机数的摘要逐位相同 → (问题, 比了几步)。"""
    s = min(active(rec), len(old["action_cmd"]))
    bad = [w for w, k, n in (("整份状态", "flat", s + 1), ("实发的命令", "action_cmd", s), ("策略给的命令", "walk_raw", s), ("加过账的命令", "action_policy", s), ("采样的步", "sampled", s)) if not np.array_equal(rec[k][:n], old[k][:n])]
    noise = lambda r: [[x["step"], x["noise"]] for x in r["meta"]["samples"] if x["step"] <= s]
    return bad + ([] if noise(rec) == noise(old) and noise(rec) else ["随机数"]), s


def as_twin(fed, truth):
    """第 3 条：镜像、眼睛都开着、喂真值的，和真值那支整局（含停住的）逐位相同。"""
    return [w for w, k in (("整份状态", "flat"), ("命令", "action_cmd"), ("策略给的命令", "walk_raw"), ("收到的状态", "given"), ("规则乙", "rule_count"), ("区域", "rule_in"), ("裁判", "judge")) if not np.array_equal(fed[k], truth[k], equal_nan=fed[k].dtype.kind == "f")] + ([] if fed["meta"]["event"] == truth["meta"]["event"] and fed["meta"]["others"] == truth["meta"]["others"] else ["报的事"])


def never_again(old, num=None):
    """照旧记录推：P 会不会在这一局里重新认（看真值）→ 头一次重新认在第几步，不会是 None。"""
    o, over, g, hand = old["state_obj_pos"], old["walk_over"].astype(bool), old["action_cmd"][:, 6], old["state_eef_pos"]
    c, door, seat = old["meta"]["walk"]["changed"], True, o[0, BOWL, :2]
    for n in range(1, len(o)):
        if n == c:
            seat, door = o[n, PLATE, :2], not (over[n - 1] or np.linalg.norm(o[n, BOWL] - o[n, PLATE]) < 0.1)
            continue
        late = c is not None and n > c
        near = np.linalg.norm(o[n, BOWL] - o[n, PLATE]) < 0.1 if late else np.linalg.norm(hand[n] - o[n, BOWL]) < 0.15
        door = door and not ((over[n - 1] if late else g[n - 1] > 0) or near)
        if door and np.hypot(*(o[n, PLATE if late else BOWL, :2] - seat)) > 0.001:
            return n
    return None


def received(rec, x, num, q):
    """第 5 条前一半：中间层每一步收到的七项 = 真的状态，盘子那一行换成从报告换算的（看真值的原样）→ (哪几步不同, 几步)。摘要逐位比。"""
    P, Q = rec["state_obj_pos"].copy(), rec["state_obj_quat"].copy()
    if x["arm"] in (SEE, LATE):
        first, k = rec["eye_pos"][0], rec["hand_k"]
        p = rec["eye_pos"][k]
        P[:len(k), PLATE] = np.stack([p[:, 0], p[:, 1], num.z + (p[:, 2] - first[2])], 1)
        Q[:len(k), PLATE] = q
    S = {f: rec[f"state_{f}"] for f in KEYS} | {"obj_pos": P, "obj_quat": Q}
    T = len(rec["given"])
    return [n for n in range(T) if rec["given"][n].tolist() != [digest(S[f][n]) for f in KEYS]], T


def told_right(rec, x):
    """第 5 条：送给眼睛的只有图、深度、标定、名字；它的进程里没有不该有的模块。"""
    m, M = rec["meta"], len(rec["eye_n"])
    want = {"begin fovy mat names pos size target": 1, "see depth rgb": M}
    return ([] if m["sent"] == want else [f"送过的不对：{sorted(m['sent'])}"]) + ([] if m["eye"]["barred"] == [] and m["last"]["barred"] == [] and m["eye"]["find"] == "gdino" else ["眼睛的进程里有不该有的模块，或者不是那个认名字的"])


def touched(rec):
    """第 7 条：裁判直接读的接触，和子步记录器最后一个小拍的逐步相同 → (哪几步不同, 几步)。"""
    last = (rec["contact_mask"] >> np.uint32(24)) & 1 > 0
    cls = rec["contact_class"]
    want = np.stack([last[:, cls == c].any(1) for c in ("finger_l", "finger_r", "palm")], 1)
    return np.flatnonzero((want != rec["judge"][:, 1:]).any(1)).tolist(), len(want)


def hidden(rec, x, num):
    """半路没了：拿起来的下一步，执行命令以前，盘子一次放到桌子底下，别的一个数没动；以后不动，画面里一个像素都没有 → 问题。没拿起来的不挪。"""
    c, at = rec["meta"]["changed"], rec["slide_step"].tolist()
    if c is None:
        return [] if not at else ["没拿起来却挪了"]
    if at != [c + 1]:
        return [f"该在第 {c + 1} 步挪，挪在 {at}"]
    a, b = rec["slide_before"][0], rec["slide_after"][0]
    want = a.copy()
    want[31:33], want[33], want[69:75] = num.under, b[33], 0.0
    bad = [] if np.array_equal(a, rec["flat"][c]) and np.array_equal(b, want) and 0 < b[33] < 0.01 else ["挪的时候别的也变了，或者地方不对"]
    p = rec["state_obj_pos"][c + 1:, PLATE]
    bad += [] if 1000 * np.linalg.norm(p - p[-1], axis=1).max() < 1 else ["挪走以后还在动"]
    return bad + ([] if not rec["eye_truth"][c + 1:].any() else ["画面里还有"])


def sourced(rec, x, plan):
    """这个文件该是哪一局：编号、种子、起点、提交、模型、滑的向量、镜像的设施 → 问题。"""
    m, e = rec["meta"], x["episode"]
    want = {"batch": x["batch"], "cell": x["cell"], "arm": x["arm"], "episode": e, "seed": 309000 + e, "start": e % STARTS, "instr": 9, "scene": 8, "file": x["path"].split("/", 1)[1], "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "slow": 100 if x["arm"] == LATE else 0, "layout": "goal" if x["cell"] == "moved" else "here", "way": "walk" if x["arm"] == TWICE else "again",
            "vector": f"runs/gen2_walk/walk/steps/goal_walk_i09_ep{e:03d}.npz" if x["cell"] == "slide" else None}
    bad = [f"{k} 不对" for k, v in want.items() if m.get(k, "没有") != v]
    T, H = active(rec), 0 if m["event"]["kind"] == SILENT or not active(rec) else STAY
    bad += [] if len(rec["flat"]) == T + H + 1 and len(rec["hand_k"]) == T + 1 else ["长度"]
    if "eye_n" in rec:
        bad += [] if len(rec["eye_n"]) == T + 1 and np.array_equal(rec["eye_n"], np.arange(T + 1)) else ["张数"]
        a, b = ({n: (p.tolist(), q.tolist()) for n, p, q in zip(rec[f"{w}_names"], rec[f"{w}_pos"], rec[f"{w}_quat"])} for w in ("fixture", "mirror"))
        bad += [] if a == b else ["镜像的设施"]
        o = rec["flat"][:T + 1, 31:34]
        bad += [] if np.array_equal(rec["eye_plate"], o) else ["镜像刷新以后的盘子不是整份状态里的"]
    if x["cell"] == "slide" and m.get("changed") is not None:
        v = load(m["vector"])["meta"]["placed"]["offset"]
        bad += [] if m["slid"]["piece"][:2] == [a / 10 for a in v] else ["滑的向量"]
    return bad


def behind(rec, num):
    """第 10 条：当场量的（连脚印）从 0 排队，看完的时刻 > 50 × 到手步 才算晚 → (晚的几张, 第 0 张以后几张)。"""
    t, late, ms = 0.0, 0, 1000 * (rec["eye_sec"] + rec["eye_still"])
    for m in range(1, len(ms)):
        t = max(t, num.beat * m) + ms[m]
        late += t > num.beat * rec["eye_a"][m]
    return late, len(ms) - 1


# ======================================================================
# 一局：数成一行
# ======================================================================
def lean(q0, q):
    """开局时朝上的那条轴，现在和竖直差几度（xyzw），照 P。"""
    down = lambda v: np.array([2 * (v[0] * v[2] - v[1] * v[3]), 2 * (v[1] * v[2] + v[0] * v[3]), 1 - 2 * (v[0] ** 2 + v[1] ** 2)])      # 世界的竖直方向，在东西自己身上怎么指
    return float(np.degrees(np.arccos(np.clip(down(q0) @ down(q), -1, 1))))


def knocked(rec):
    """碰倒别的，只看末帧：奶酪、酒瓶和第 0 帧比，挪了 20 毫米或者歪了 30 度。"""
    O, Q = rec["state_obj_pos"], rec["state_obj_quat"]
    return any(1000 * np.linalg.norm(O[-1, i] - O[0, i]) >= BUMP_MM or lean(Q[0, i], Q[-1, i]) >= BUMP_DEG for i in OTHERS)


flat_mm = lambda a, b: 1000 * float(np.hypot(a[0] - b[0], a[1] - b[1]))


def brief(rec, x, num=None):
    num, m, T = num or rules(), rec["meta"], active(rec)
    ev, O = m["event"], rec["state_obj_pos"]
    r = {"batch": x["batch"], "cell": x["cell"], "arm": x["arm"], "episode": x["episode"], "start": x["episode"] % STARTS, "steps": T, "event": ev["kind"], "changed": m["changed"], "bump": knocked(rec), "placed": False, "first": None, "right": False, "wrong": None, "at": None}
    if T:
        won = rec["judge"][:, 0]
        hit = np.flatnonzero(won[:T])
        r |= {"placed": bool(len(hit)), "first": int(hit[0]) + 1 if len(hit) else None, "bowl": flat_mm(O[-1, BOWL], O[-1, PLATE])}
        if ev["kind"] == PLACED:
            r |= {"at": T, "right": bool(won[T - 1] and won[-1] and not rec["judge"][-1, 1:].any()), "off": flat_mm(O[T, BOWL], O[T, PLATE]), "wait": int(rec["rule_count"][T]) - num.hold}
            r["wrong"] = None if r["right"] else WHY[3] if not won[T - 1] else WHY[4] if not won[-1] else WHY[5]
        else:
            r["wrong"] = WHY[0] if ev["kind"] == VANISHED else WHY[2] if r["placed"] else WHY[1]
        c = m["changed"]
        if "again_open" in rec and c is not None:                   # 拿起来以后那道门；最后一次认的位置，离那一刻的真盘子
            shut = np.flatnonzero(~rec["again_open"][c - 1:])
            news = np.flatnonzero(rec["again_new"][c:]) + c + 1
            n = int(news[-1]) if len(news) else c
            r |= {"door": int(shut[0]) + c if len(shut) else None, "known": flat_mm(rec["again_seen"][n - 1], O[n, PLATE])}
    else:
        r["wrong"] = WHY[1]
    if "eye_n" in rec and x["arm"] != FED:
        k, of = rec["hand_k"], rec["hand_of"]
        kind, fresh = rec["eye_kind"], rec["eye_kind"] == 0
        real, seen = rec["eye_plate"], rec["eye_pos"]
        r |= {"kinds": np.bincount(kind, minlength=6).tolist(), "finds": int(rec["eye_looked"][1:].sum()), "found": int(rec["eye_found"][1:].sum()), "miss": [flat_mm(seen[n], real[n]) for n in np.flatnonzero(fresh)], "hand": [flat_mm(rec["hand_plate"][n], O[n, PLATE]) for n in range(T + 1)] if fresh.any() else [], "slid": [flat_mm(real[n], real[rec["eye_of"][n]]) for n in np.flatnonzero(kind == 5)]}
        if ev["kind"] == PLACED:
            r |= {"ages": [T - int(k[T]), int(k[T] - of[T]), T - int(of[T])], "state": KIND[rec["hand_kind"][T]]}
    if x["batch"] == "gone" and T:
        c, g = m["changed"], rec["action_cmd"][:, 6]
        r |= {"both": bool(rec["judge"][-1, 1] and rec["judge"][-1, 2]), "opened": c is None or bool((g[c:] < 0).any()), "stayed": len(g) - T == STAY}
        r["stopped"] = ev["kind"] == VANISHED and r["both"] and not r["opened"] and r["stayed"]
    return r


# ======================================================================
# 区间、判据
# ======================================================================
def picks():
    return np.random.default_rng(SEED_DRAW).integers(0, STARTS, (DRAWS, STARTS))


def at_share(v, p):
    """排好序的 v，第 p × (个数 − 1) 个（从 0 数），线性插值，精确分数。"""
    spot = p * (len(v) - 1)
    i, part = int(spot), spot - int(spot)
    return v[i] if part == 0 else v[i] + part * (v[i + 1] - v[i])


def contrast(cells, pick):
    """cells：[[(起点, 整数的差)]]，先按格平均再等权 → {diff, lo, hi：精确分数，百分点；比了几对；多了几个、少了几个}。各格用同一张起点表，分母每次重数。"""
    if not cells or any(not g for g in cells):
        return None
    total, size = None, Fraction(100, len(cells))
    for g in cells:
        by, many = np.zeros(STARTS, np.int64), np.zeros(STARTS, np.int64)
        for s, d in g:
            by[s] += d
            many[s] += 1
        up, down = by[pick].sum(1).tolist(), many[pick].sum(1).tolist()
        mine = [Fraction(a, b) if b else None for a, b in zip(up, down)]
        if None in mine:
            raise ValueError("有一次重抽，这一格一对都没有")
        total = mine if total is None else [a + b for a, b in zip(total, mine)]
    total.sort()
    every = [d for g in cells for _, d in g]
    more, less = sum(d > 0 for d in every), sum(d < 0 for d in every)
    return {"diff": sum(Fraction(sum(d for _, d in g), len(g)) for g in cells) * size, "lo": at_share(total, ENDS[0]) * size, "hi": at_share(total, ENDS[1]) * size, "对": len(every), "多": more, "少": less, "McNemar": mcnemar(more, less)}


def mcnemar(a, b):
    """两边的精确检验，没有校正。"""
    n = a + b
    return min(Fraction(1), Fraction(2 * sum(comb(n, i) for i in range(min(a, b) + 1)), 2 ** n)) if n else Fraction(1)


GO = {True: "五条都过：这一句能当三层演示的候选（盘子的位置、“放好了”不靠仿真，碗还是真值），和 U 的结果合起来另写设计，另行批准",
      False: "有一条没过：停下，没过的逐条列原因，不从别的条过了去推它，不加局，不改线"}


def verdict(C, said, gone, num=None):
    """C：{"一": 区间, "二": …, "三": …, "四": …}；said = (报了“放好了”的局数, 其中说对的)，三格直接相加；gone = (报“放好了”的局数, 停对的局数)。端点碰线算没过；“至少”“0 局”照数比。"""
    num = num or rules()
    one, two, four = C["一"]["lo"] > num.lines["一"], C["二"]["lo"] > num.lines["二"], C["四"]["hi"] < num.lines["四"]
    parts = [said[0] > 0 and Fraction(said[1], said[0]) >= num.share, said[1] >= num.many, C["三"]["lo"] > num.lines["三"]]
    five = gone[0] == 0 and gone[1] >= num.stop
    V = {"一": bool(one), "二": bool(two), "三": all(parts), "三 分": [bool(p) for p in parts], "四": bool(four), "五": bool(five)}
    return V | {"都过": all(V[k] for k in "一二三四五"), "说": GO[all(V[k] for k in "一二三四五")] + ("" if two else "。二没过：只说没证明照眼睛更新比真值只算两次好，先查接线和耗时")}


# ======================================================================
# 报表
# ======================================================================
def spreads(v):
    v = np.asarray([a for a in v if a is not None], float)
    return {"个": int(len(v))} | ({"中位": float(np.median(v)), "95%": float(np.percentile(v, 95)), "最小": float(v.min()), "最大": float(v.max())} if len(v) else {})


def report(rows, num=None):
    num, pick, R = num or rules(), picks(), {}
    at = {(r["batch"], r["cell"], r["arm"], r["episode"]): r for r in rows}
    main = lambda c, w: [r for r in rows if (r["batch"], r["cell"], r["arm"]) == ("main", c, w)]

    def pair(c, one, two, key):
        return [(r["start"], int(r[key]) - int(at["main", c, two, r["episode"]][key])) for r in main(c, one)]
    three = lambda one, two, key: contrast([pair(c, one, two, key) for c in CELLS], pick)
    C = {"一": three(SEE, TRUTH, "placed"), "二": contrast([pair("slide", SEE, TWICE, "placed")], pick), "三": three(SEE, TRUTH, "right"), "四": three(SEE, TRUTH, "bump")}
    more = {f"放成 看图 − 真值 {SAY[c]}": contrast([pair(c, SEE, TRUTH, "placed")], pick) for c in CELLS} | {f"说对 看图 − 真值 {SAY[c]}": contrast([pair(c, SEE, TRUTH, "right")], pick) for c in CELLS}
    more |= {"第二条前一段 真值 − 补偿只算两次": contrast([pair("slide", TRUTH, TWICE, "placed")], pick), "第二条后一段 看图 − 真值": contrast([pair("slide", SEE, TRUTH, "placed")], pick), "说对 看图 − 补偿只算两次": contrast([pair("slide", SEE, TWICE, "right")], pick)}
    more |= {f"{say} {a} − {b}": contrast([pair("slide", one, two, key)], pick) for key, say in (("placed", "放成"), ("right", "说对")) for one, two, a, b in ((LATE, SEE, "再晚两步", "看图"), (LATE, TRUTH, "再晚两步", "真值"))}
    arms = {}
    for c in CELLS:
        for w in (TRUTH, SEE, *((TWICE, LATE) if c == "slide" else ())):
            X = main(c, w)
            said = [r for r in X if r["event"] == PLACED]
            d = {"局": len(X), "放成": sum(r["placed"] for r in X), "报了": len(said), "说对": sum(r["right"] for r in X), "误停": [r["episode"] for r in X if r["event"] == VANISHED], "没动": [r["episode"] for r in X if r["event"] == UNSEEN], "没拿起来": [r["episode"] for r in X if r["changed"] is None], "碰倒别的": sum(r["bump"] for r in X), "没说对": {k: sum(r["wrong"] == k for r in X) for k in WHY}, "放成了没报": sum(r["placed"] and r["event"] != PLACED for r in X),
                 "报在第几步": spreads([r["at"] for r in said]), "谓词头一次成立": spreads([r["first"] for r in X]), "从头一次成立到报": spreads([r["at"] - r["first"] for r in said if r["first"] is not None]), "碗最后离真盘子": spreads([r.get("bowl") for r in X])}
            if w != TWICE:
                d |= {"门关在第几步": spreads([r.get("door") for r in X]), "最后认的离真盘子": spreads([r.get("known") for r in X]) | {"10 毫米以内": sum(r.get("known") is not None and r["known"] <= 10 for r in X)}}
            if w in (SEE, LATE):
                kinds = np.sum([r["kinds"] for r in X], 0) if X else np.zeros(6, int)
                T = {r["episode"]: r for r in main(c, TRUTH)}
                early = [r["door"] - T[r["episode"]]["door"] for r in X if r.get("door") is not None and T[r["episode"]].get("door") is not None]
                d |= {"报的时候": {k: spreads([r["ages"][i] for r in said]) for i, k in enumerate(("最新那份几步以前拍的", "它和最近一次新鲜差几步", "最近一次新鲜几步以前"))} | {"新鲜": sum(r["state"] == KIND[0] for r in said), "相容": sum(r["state"] == KIND[5] for r in said), "多等了几步": spreads([r["wait"] for r in said]), "多等过的局": sum(r["wait"] > 0 for r in said)},
                      "状态": dict(zip(KIND, kinds.tolist())), "新鲜的差": spreads([v for r in X for v in r["miss"]]), "手上的差": spreads([v for r in X for v in r["hand"]]), "相容时盘子挪了": spreads([v for r in X for v in r["slid"]]) | {"10 毫米以上": sum(v >= 10 for r in X for v in r["slid"])}, "按名字重找": [sum(r["finds"] for r in X), sum(r["found"] for r in X)],
                      "门比真值那支": spreads(early) | {"早": sum(v < 0 for v in early), "晚": sum(v > 0 for v in early)}}
            arms[f"{SAY[c]} {SAY[w]}"] = d
    see = [r for c in CELLS for r in main(c, SEE)]
    said = [r for r in see if r["event"] == PLACED]
    G, E = [r for r in rows if r["batch"] == "gone"], [r for r in rows if r["batch"] == "none"]
    gone = {"局": len(G), "报放好了": sum(r["event"] == PLACED for r in G), "停对": sum(r.get("stopped", False) for r in G), "没拿起来": sum(r["changed"] is None for r in G), "逐局": [[r["episode"], r["changed"], r["event"], r["steps"], None if r["changed"] is None else r["steps"] - r["changed"], r.get("both"), r.get("opened"), r.get("stopped", False)] for r in G]}
    R |= {"五条": C, "别的差": more, "各支": arms, "三格看图": {"局": len(see), "报了": len(said), "说对": sum(r["right"] for r in see)}, "半路没了": gone, "一开始就没有": {"局": len(E), "没动、报没看到": sum(r["event"] == UNSEEN and r["steps"] == 0 for r in E), "逐局": [[r["episode"], r["event"], r["steps"]] for r in E]}}
    R["报错的"] = [[r["cell"], r["arm"], r["episode"], r["at"], round(r["off"], 3), r["wrong"]] for c in CELLS for w in (TRUTH, SEE, TWICE, LATE) for r in main(c, w) if r["event"] == PLACED and not r["right"]]
    R["判"] = verdict(C, (len(said), sum(r["right"] for r in said)), (gone["报放好了"], gone["停对"]), num)
    return R


def predictions(R):
    """双方预测逐条判：连着写的都对才算。→ [(谁, 第几条, 说的, 实际, 成立没有)]。"""
    C, V, A, S, G = R["五条"], R["判"], R["各支"], R["三格看图"], R["半路没了"]
    d = {k: C[k]["diff"] for k in C}
    hold = lambda v, a, b: Fraction(str(a)) <= v <= Fraction(str(b))
    say, sure = Fraction(100 * S["说对"], S["报了"]) if S["报了"] else Fraction(-1), Fraction(100 * S["说对"], S["局"])
    truth = sum(Fraction(100 * A[f"{SAY[c]} 真值"]["说对"], A[f"{SAY[c]} 真值"]["局"]) for c in CELLS) / 3
    late = R["别的差"]["放成 再晚两步 − 看图"]["diff"]
    f, ok = lambda v: f"{float(v):+.2f}", lambda b: "过" if b else "没过"
    three = f"{ok(V['三'])}；报了的里说对 {float(say):.1f}%，看图说对 {float(sure):.1f}%，差 {f(d['三'])}"
    five = f"{ok(V['五'])}；报“放好了” {G['报放好了']} 局，停对 {G['停对']}"
    return [("Claude", 1, "第一条过，差在 −2.5～+1.5", f"{ok(V['一'])}，{f(d['一'])}", V["一"] and hold(d["一"], -2.5, 1.5)), ("Claude", 2, "第二条过，差在 +58～+75", f"{ok(V['二'])}，{f(d['二'])}", V["二"] and hold(d["二"], 58, 75)),
            ("Claude", 3, "第三条过；报了的里说对 96%～99.5%，看图说对 84%～95%，差 −4～+2", three, V["三"] and hold(say, 96, 99.5) and hold(sure, 84, 95) and hold(d["三"], -4, 2)), ("Claude", 4, "真值三格平均说对 86%～97%", f"{float(truth):.1f}%", hold(truth, 86, 97)),
            ("Claude", 5, "第四条过，差 −1.5～+1.5", f"{ok(V['四'])}，{f(d['四'])}", V["四"] and hold(d["四"], -1.5, 1.5)), ("Claude", 6, "第五条过，报“放好了”0 局，停住的至少 39 局", five, V["五"] and G["报放好了"] == 0 and G["停对"] >= 39), ("Claude", 7, "再晚两步，放成比不再晚的低 0～6", f(late), hold(-late, 0, 6)),
            ("Astra", 1, "第一条过，差 −3～+1", f"{ok(V['一'])}，{f(d['一'])}", V["一"] and hold(d["一"], -3, 1)), ("Astra", 2, "第二条过，差 +56～+71", f"{ok(V['二'])}，{f(d['二'])}", V["二"] and hold(d["二"], 56, 71)),
            ("Astra", 3, "第三条不过；报了的里说对 92%～98%，看图说对 74%～89%，差 −7～0", three, not V["三"] and hold(say, 92, 98) and hold(sure, 74, 89) and hold(d["三"], -7, 0)), ("Astra", 4, "真值三格平均说对 76%～91%", f"{float(truth):.1f}%", hold(truth, 76, 91)),
            ("Astra", 5, "第四条过，差 −1～+1", f"{ok(V['四'])}，{f(d['四'])}", V["四"] and hold(d["四"], -1, 1)), ("Astra", 6, "第五条过，报“放好了”0 局，符合要求停下的 38～40", five, V["五"] and G["报放好了"] == 0 and 38 <= G["停对"] <= 40), ("Astra", 7, "再晚两步，放成率差（更晚减常规）−8～+1", f(late), hold(late, -8, 1))]


def leaves(R, at=""):
    """报表摊平成 {路径: 数}，和另写的那份一个一个比。精确分数写成 "分子/分母"。"""
    if isinstance(R, dict):
        return {k: v for a, b in R.items() for k, v in leaves(b, f"{at}/{a}").items()}
    if isinstance(R, (list, tuple)):
        return {k: v for a, b in enumerate(R) for k, v in leaves(b, f"{at}/{a}").items()} | {f"{at}/几个": len(R)}
    return {at: f"{R.numerator}/{R.denominator}" if isinstance(R, Fraction) else R}


if __name__ == "__main__":
    r, X = rules(), registered()
    assert sha_of(design()) == SHA and Counter(x["batch"] for x in X) == {"main": 1600, "gone": 40, "none": 10, "check": 40, "time": 10} and len({x["path"] for x in X}) == 1700 and sum(x["old"] is not None for x in X) == 610
    print(vars(r))
