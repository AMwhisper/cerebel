"""认整个形状（X）· 核对和报表这边（设计见 docs/gen2/shape.md 第 6～8 节和登记）。只用 numpy、标准库和 W 的 see_stats.py（那份也只用这两样）；不载入接线、眼睛、中间层和跑批那份数：清单、门槛都从设计原文和登记里读，手上的数、规则乙那几个照 W 的登记。

    num = rules(); X = registered()                 # 写死的数；清单：哪一批、哪一格、哪一支、几号，在哪个文件，对照是哪一份
    sourced、as_same、placed_right、slid_right、by_eye ……      # 一局的核对：遇到不对的不提前返回
    r = brief(rec, x, num); R = report(rows, num)   # 一局数成一行；全部的数，R["判"] 是六条判据和该走哪一步，只给结论，不打开任何东西
"""
import re
from collections import Counter
from fractions import Fraction
from functools import cache
from pathlib import Path

import numpy as np

from cerebel.evaluation import see_stats as st

DOC = Path(__file__).resolve().parents[3] / "docs/gen2/shape.md"
SHA, BYTES, TITLE = "d197544656e5094c1d0acefc2a4e10332ee84ffb748590acb023969014395cab", 19661, "# 认整个形状（X）· 设计第 3 稿"
CELLS, TRUTH, SHAPE, SEE, FED = st.CELLS, "truth", "shape", "see", "fed"
SAY = st.SAY | {SHAPE: "新看图", SEE: "旧看图"}
KIND = ("对上了", "没找到", "不在了", "点太少", "没对上")
OUT, W, N = "runs/gen2_shape", "runs/gen2_see", "runs/gen2_walk"
WHY, PLACED, VANISHED, UNSEEN, SILENT = st.WHY, st.PLACED, st.VANISHED, st.UNSEEN, st.SILENT
BOWL, PLATE = st.BOWL, st.PLATE
SEED_DRAW, SEED_ANGLE, HOP = 20280302, 20280301, 0.05               # 重抽；开局就挪的方向；挪多远，米
NEW = ("fit", "move", "turn", "both", "used", "rounds", "again")    # 新看图比旧的多存的
active, flat_mm, spreads, contrast, load = st.active, st.flat_mm, st.spreads, st.contrast, st.load


def text():
    return DOC.read_text()


def design():
    raw = DOC.read_bytes()
    a = raw.index(TITLE.encode())
    return raw[a:a + BYTES]


class Rules:
    """W 的那几个数照 W 的登记；X 的从设计第 6、8 节读。"""

    def __init__(self):
        d, w = design().decode(), st.rules()
        self.w, self.z, self.hold, self.beat, self.under = w, w.z, w.hold, w.beat, w.under
        row = lambda k: next(x for x in d.split("\n") if x.startswith(f"| {k}、"))
        minus = lambda p, x: st.minus(re.search(p, x).group(1))
        self.lines = {"一": minus(r"下界 > (−\d+) 个百分点", row("一")), "二": minus(r"下界 > (−\d+)。三样都要", row("二")), "四": minus(r"下界 > (−\d+) \|", row("四")), "五": minus(r"上界 < (\+\d+) \|", row("五"))}
        share, self.many, self.of = map(int, re.search(r"至少 (\d+)%（一次都没报算没过）；至少 (\d+)/(\d+)；", row("二")).groups())
        off, part, run = re.search(r"水平差超过 (\d+) 毫米的 \| 不超过 ([\d.]+)%，而且没有一局连着 (\d+) 张", row("三")).groups()
        self.share, self.off, self.part, self.run = Fraction(share, 100), int(off), Fraction(part) / 100, int(run)
        self.stop = int(re.search(r"报“放好了”的 0 局；停对的至少 (\d+) 局", row("六")).group(1))
        self.behind = Fraction(int(re.search(r"晚于写死的钟的不超过 (\d)%", d).group(1)), 100)
        assert self.of == 600 and f"default_rng({SEED_DRAW})" in d and f"default_rng({SEED_ANGLE}).random((200, 10))" in d


@cache
def rules():
    return Rules()


def registered():
    """照登记 a 的原文推 → [{batch, cell, arm, episode, path, old}]。old：该整局逐位对的 W 的那一份，没有的是 None。"""
    t, span = text(), lambda s: list(range(int(s[0]), int(s[1]) + 1))
    got = lambda p: span(re.search(p, t).groups())
    main = got(r"main：编号 (\d+)～(\d+)。三格的 truth、shape，1,200；slide 的 see，200")
    gone, none = got(r"gone：here 的 shape，(\d+)～(\d+)，40"), got(r"none：here 的 shape，(\d+)～(\d+)，10")
    fed, old, time = got(r"check：三格的 fed，(\d+)～(\d+)，30"), got(r"old：三格的 truth，(\d+)～(\d+)，30"), got(r"time：here 的 shape，(\d+)～(\d+)，单进程，10")
    out = [("main", c, w, e) for c in CELLS for w in (TRUTH, SHAPE) for e in main] + [("main", "slide", SEE, e) for e in main] + [("gone", "here", SHAPE, e) for e in gone] + [("none", "here", SHAPE, e) for e in none]
    out += [("check", c, FED, e) for c in CELLS for e in fed] + [("old", c, TRUTH, e) for c in CELLS for e in old] + [("time", "here", SHAPE, e) for e in time]
    return [{"batch": b, "cell": c, "arm": w, "episode": e, "path": f"{b}/steps/{c}_{w}_ep{e:03d}.npz", "old": f"{W}/main/steps/{c}_truth_ep{e:03d}.npz" if b == "old" else None} for b, c, w, e in out]


def vector_of(x):
    """滑的向量该从哪一局读；不滑的没有。新编号的写登记的那个目录。"""
    if x["cell"] != "slide":
        return None
    return f"{N}/walk/steps/goal_walk_i09_ep{x['episode']:03d}.npz" if x["batch"] == "old" else f"{OUT}/main/steps/moved_truth_ep{x['episode']:03d}.npz"


@cache
def directions():
    return 2 * np.pi * np.random.default_rng(SEED_ANGLE).random((200, 10))


# ======================================================================
# 一局：核对
# ======================================================================
def sourced(rec, x, plan):
    """这个文件该是哪一局：编号、种子、起点、提交、模型、镜像的设施、长度，旧图放没放掉和定下来的一样 → 问题。"""
    m, e = rec["meta"], x["episode"]
    want = {"batch": x["batch"], "cell": x["cell"], "arm": x["arm"], "episode": e, "seed": 309000 + e, "start": e % st.STARTS, "instr": 9, "scene": 8, "file": x["path"].split("/", 1)[1], "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "slow": 0, "layout": "goal" if x["cell"] == "moved" else "here", "way": "again", "vector": vector_of(x)}
    bad = [f"{k} 不对" for k, v in want.items() if m.get(k, "没有") != v]
    T, H = active(rec), 0 if m["event"]["kind"] == SILENT or not active(rec) else st.STAY
    bad += [] if len(rec["flat"]) == T + H + 1 and len(rec["hand_k"]) == T + 1 else ["长度"]
    if (x["arm"] != TRUTH) != ("eye_n" in rec):
        bad.append("该开眼睛的没开，或者不该开的开了")
    if "eye_n" in rec:
        bad += [] if len(rec["eye_n"]) == T + 1 and np.array_equal(rec["eye_n"], np.arange(T + 1)) else ["张数"]
        a, b = ({n: (p.tolist(), q.tolist()) for n, p, q in zip(rec[f"{w}_names"], rec[f"{w}_pos"], rec[f"{w}_quat"])} for w in ("fixture", "mirror"))
        bad += [] if a == b else ["镜像的设施"]
        bad += [] if np.array_equal(rec["eye_plate"], rec["flat"][:T + 1, 31:34]) else ["镜像刷新以后的盘子不是整份状态里的"]
        if x["arm"] != SEE:
            bad += [] if m["eye"].get("free") is plan["free"] else ["旧图放没放掉，和定下来的不一样"]
    return bad


def as_same(rec, old):
    """第 1 条：老编号和 W 的真值那支，整局（含停住的 20 步）逐位相同。"""
    keys = (("整份状态", "flat"), ("实发的命令", "action_cmd"), ("策略给的命令", "walk_raw"), ("加过账的命令", "action_policy"), ("采样的步", "sampled"), ("收到的状态", "given"), ("规则乙", "rule_count"), ("裁判", "judge"))
    bad = [w for w, k in keys if not np.array_equal(rec[k], old[k], equal_nan=rec[k].dtype.kind == "f")]
    noise = lambda r: [[s["step"], s["hist"], s["noise"]] for s in r["meta"]["samples"]]
    return bad + ([] if noise(rec) == noise(old) and noise(rec) else ["随机数"]) + ([] if all(rec["meta"][k] == old["meta"][k] for k in ("event", "others", "changed")) else ["报的事"])


def received(rec, x, num, q):
    """中间层每一步收到的七项 = 真的状态，盘子那一行换成从报告换算的；听眼睛的两支照同一个式子 → (哪几步不同, 几步)。"""
    return st.received(rec, x | {"arm": SEE} if x["arm"] == SHAPE else x, num, q)


def told_right(rec, x):
    """送给眼睛的只有图、深度、标定、名字；它的进程里没有不该有的模块；开的是该开的那一种眼睛。"""
    new = x["arm"] != SEE
    return st.told_right(rec, x) + ([] if (rec["meta"]["eye"].get("shape") is True) == new else ["眼睛的进程不是该开的那一种"])


def by_eye(rec, x):
    """第 3 条：新看图真的在用眼睛：盘子那一行换过，不走 W 的脚印，不出现“相容”，报的事和记录里写的是新的五种名字 → (问题, 换过的几步)。"""
    m, bad = rec["meta"], []
    has = {k for k in rec if k.startswith("eye_")}
    bad += [] if {f"eye_{k}" for k in NEW} <= has and not has & {"eye_share", "eye_still"} else ["存的不是新看图的样子"]
    bad += [] if m["kinds"] == {str(i): k for i, k in enumerate(KIND)} else ["状态写的不是新的五种名字"]
    bad += [] if rec["eye_kind"].min() >= 0 and rec["eye_kind"].max() <= 4 and np.array_equal(rec["eye_kind"], rec["eye_why"]) and np.array_equal(rec["eye_kind"] == 0, rec["eye_fresh"]) else ["出现了五种以外的状态"]
    if m["event"]["kind"] == PLACED:
        bad += [] if m["event"].get("state") == KIND[0] else ["报的时候写的不是“对上了”"]
    if "given" not in rec:
        return bad, 0
    n = len(rec["given"])
    raw = np.array([st.digest(rec["state_obj_pos"][i]) for i in range(n)])
    swapped = int((rec["given"][:, st.KEYS.index("obj_pos")] != raw).sum())
    return bad + ([] if swapped == n else [f"有 {n - swapped} 步收到的就是真盘子"]), swapped


def old_eye(rec, x):
    """旧看图走的是 W 自己的类和眼睛：存的样子、状态的名字都还是 W 的。"""
    has = {k for k in rec if k.startswith("eye_")}
    return ([] if {"eye_share", "eye_still"} <= has and not has & {f"eye_{k}" for k in NEW} else ["存的不是旧看图的样子"]) + ([] if rec["meta"]["kinds"] == {str(i): k for i, k in enumerate(st.KIND)} else ["状态写的不是 W 的六种名字"])


def placed_right(rec, x):
    """开局就挪：候选方向是表里同编号那一行，照次序试，试成的那个就是登记的；原位、滑的不挪。"""
    p = rec["meta"]["placed"]
    if x["cell"] != "moved":
        return [] if p["moved"] is None and p["offset"] == [0.0, 0.0] and not p["tries"] else ["不该挪的挪了"]
    row = directions()[x["episode"] - 400].tolist() if x["batch"] != "old" else [t["angle"] for t in p["tries"]]
    tries = p["tries"]
    a = tries[-1]["angle"] if tries else 0.0
    ok = tries and [t["angle"] for t in tries] == row[:len(tries)] and all(t["why"] for t in tries[:-1]) and tries[-1]["why"] is None and p["moved"] == "plate_1" and p["offset"] == (HOP * np.array([np.cos(a), np.sin(a)])).tolist()
    return [] if ok else ["挪的方向不是表里的那一个"]


def slid_right(rec, x, offset):
    """滑：登记的向量 = 同编号登记的那一个，没拿起来的也核；真的滑了哪几步，照这一支自己的拿起步、拿起以后头一次张爪的那一步（那一步还滑）、整局走了几步另推；每一段的位移等于向量的十分之一，别的不动 → (问题, 几段)。"""
    m, s, g, O, G = rec["meta"], rec["meta"]["slid"], rec["action_cmd"][:, 6], rec["state_obj_pos"][:, BOWL, 2], rec["state_gripper_qpos"]
    piece = np.array([offset[0], offset[1], 0.0]) / 10
    bad = [] if s["piece"] == piece.tolist() and m["offset"] == offset else ["滑的向量不是登记的那一个"]
    up = [n for n in range(1, len(O)) if g[n - 1] > 0 and O[n] - O[0] > 0.03 and G[n, 0] - G[n, 1] >= 0.002]
    L = up[0] if up else None
    let = next((n for n in range(L + 1, len(O)) if g[n - 1] < 0), len(O)) if up else 0
    want = list(range(L + 1, min(L + 10, let, len(O) - 1) + 1)) if up else []
    bad += [] if s["lift"] == L and s["pieces"] == len(want) and rec["slide_step"].tolist() == want and np.array_equal(np.flatnonzero(rec["slide_on"]) + 1, want) else [f"滑的步：该是 {want}，记的是 {rec['slide_step'].tolist()}"]
    if want and len(rec["slide_before"]) == len(want):
        a, b = rec["slide_before"], rec["slide_after"]
        moved = a.copy()
        moved[:, 31:34] += piece
        moved[:, 69:75] = 0.0
        bad += [] if np.array_equal(a, rec["flat"][np.array(want) - 1]) and np.array_equal(b, moved) else ["有一段的位移不是向量的十分之一，或者别的也动了"]
    return bad, len(want)


def behind(rec, num):
    """钟：当场量的（对形状已经在里面）从 0 排队，看完的时刻 > 50 × 到手步 才算晚 → (晚的几张, 第 0 张以后几张)。"""
    return st.behind(rec | {"eye_still": np.zeros(len(rec["eye_sec"]))}, num)


# ======================================================================
# 一局：数成一行
# ======================================================================
def matrix(q):
    """xyzw → 旋转矩阵。"""
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def between(a, b):
    """两个方向的夹角，度；小角也准。"""
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)))


def longest(flags):
    """最长的一段连着的真 → (几个, 从第几个起)；一样长取在前的；没有是 (0, None)。"""
    best, at, run = 0, None, 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run > best:
            best, at = run, i - run + 1
    return best, at


UP = np.array([0.0, 0.0, 1.0])


def brief(rec, x, num=None):
    num = num or rules()
    r, m, T, c = st.brief(rec, x, num), rec["meta"], active(rec), rec["meta"]["changed"]
    if "eye_n" not in rec or x["arm"] == FED:
        return r
    real, seen, kind = rec["eye_plate"], rec["eye_pos"], rec["eye_kind"]
    if T and c is not None:                                         # 停下那一步手上的差，和拆开的两段
        of, now = int(rec["hand_of"][T]), rec["state_obj_pos"][T, PLATE]
        r["split"] = [flat_mm(rec["hand_plate"][T], now), flat_mm(seen[of], real[of]), flat_mm(now, real[of])]
    if x["arm"] == SEE:
        return r
    r["kinds"] = r["kinds"][:5]
    del r["slid"]
    if r["event"] == PLACED:
        r["state"] = KIND[rec["hand_kind"][T]]
    look, found = rec["eye_looked"], rec["eye_found"]
    r |= {"back": [int(n) for n in np.flatnonzero(look & found & (kind == 0)) if n], "again": int(rec["eye_again"].sum()), "rounds": int(rec["eye_rounds"].sum(1).max()), "memory": m["last"]["memory"]}
    span = np.arange(c + 1, T + 1) if c is not None else np.zeros(0, int)
    off = np.array([flat_mm(seen[n], real[n]) for n in span])
    fit = kind[span] == 0
    first, axis = matrix(rec["state_obj_quat"][0, PLATE]), {}
    for n in span:
        axis[n] = matrix(rec["state_obj_quat"][n, PLATE]) @ first.T @ UP
    most, at = longest(~fit)
    r |= {"span": len(span), "fits": int(fit.sum()), "errs": off[fit].tolist(), "over": int((off[fit] > num.off).sum()), "row": longest(fit & (off > num.off))[0], "lost": [most, None if at is None else int(span[at])], "stale": off[~fit].tolist(),
          "lean": [[between(rec["eye_turn"][n][:, 2], UP), between(axis[n], UP), between(rec["eye_turn"][n][:, 2], axis[n])] for n in span[fit]], "miss at": [[int(n), int(kind[n]), float(rec["eye_area"][n] / rec["eye_big"][n]), between(axis[n], UP)] for n in span[~fit]]}
    return r


# ======================================================================
# 判据
# ======================================================================
def picks():
    return np.random.default_rng(SEED_DRAW).integers(0, st.STARTS, (st.DRAWS, st.STARTS))


GO = {True: "六条都过：这一句能当三层演示的候选（盘子的位置、“放好了”不靠仿真，碗还是真值），和 U 的结果合起来另写设计，另行批准",
      False: "有一条没过：停下，逐条列原因，不从别的条过了去推它，不加局，不改线"}


def verdict(C, said, third, gone, num=None):
    """C：{"一": 区间, "二": …, "四": …, "五": …}；said = (报了“放好了”的局数, 其中说对的)，三格直接相加；third = (对上了几张, 其中超过 10 毫米几张, 最长连着几张)；gone = (报“放好了”的局数, 停对的局数)。端点碰线算没过；“至少”“0 局”“不超过”照数比，含等号。"""
    num = num or rules()
    two = [said[0] > 0 and Fraction(said[1], said[0]) >= num.share, said[1] >= num.many, C["二"]["lo"] > num.lines["二"]]
    three = [third[0] > 0 and Fraction(third[1], third[0]) <= num.part, third[0] > 0 and third[2] < num.run]
    V = {"一": C["一"]["lo"] > num.lines["一"], "二": all(two), "二 分": two, "三": all(three), "三 分": three, "四": C["四"]["lo"] > num.lines["四"], "五": C["五"]["hi"] < num.lines["五"], "六": gone[0] == 0 and gone[1] >= num.stop}
    V = {k: [bool(a) for a in v] if isinstance(v, list) else bool(v) for k, v in V.items()}
    every = all(V[k] for k in "一二三四五六")
    return V | {"都过": every, "说": GO[every]}


# ======================================================================
# 报表
# ======================================================================
def arm(X, twins, w):
    """一格一支。twins：同一格真值那支，{编号: 行}。"""
    said = [r for r in X if r["event"] == PLACED]
    d = {"局": len(X), "放成": sum(r["placed"] for r in X), "报了": len(said), "说对": sum(r["right"] for r in X), "误停": [r["episode"] for r in X if r["event"] == VANISHED], "没动": [r["episode"] for r in X if r["event"] == UNSEEN], "没拿起来": [r["episode"] for r in X if r["changed"] is None], "碰倒别的": sum(r["bump"] for r in X), "没说对": {k: sum(r["wrong"] == k for r in X) for k in WHY}, "放成了没报": sum(r["placed"] and r["event"] != PLACED for r in X),
         "报在第几步": spreads([r["at"] for r in said]), "谓词头一次成立": spreads([r["first"] for r in X]), "从头一次成立到报": spreads([r["at"] - r["first"] for r in said if r["first"] is not None]), "碗最后离真盘子": spreads([r.get("bowl") for r in X]), "门关在第几步": spreads([r.get("door") for r in X]), "最后认的离真盘子": spreads([r.get("known") for r in X])}
    if w == TRUTH:
        return d
    names = st.KIND if w == SEE else KIND
    d |= {"报的时候": {k: spreads([r["ages"][i] for r in said]) for i, k in enumerate(("最新那份几步以前拍的", "它和手上那一眼差几步", "手上那一眼几步以前"))} | {"手上那一份的状态": {k: sum(r["state"] == k for r in said) for k in names}, "多等了几步": spreads([r["wait"] for r in said]), "多等过的局": sum(r["wait"] > 0 for r in said)},
          "状态": dict(zip(names, np.sum([r["kinds"] for r in X], 0).tolist() if X else [0] * len(names))), "按名字重找": [sum(r["finds"] for r in X), sum(r["found"] for r in X)], "手上的差": spreads([v for r in X for v in r["hand"]]),
          "拆": {k: spreads([r["split"][i] for r in X if "split" in r]) for i, k in enumerate(("停下时手上的离真盘子", "那一眼就偏的", "那以后真盘子挪了的"))}}
    early = [r["door"] - twins[r["episode"]]["door"] for r in X if r.get("door") is not None and twins[r["episode"]].get("door") is not None]
    d["门比真值那支"] = spreads(early) | {"早": sum(v < 0 for v in early), "晚": sum(v > 0 for v in early)}
    return d | (seen_well(X) if w == SHAPE else {})


def seen_well(X):
    """新看图：第三条数的那些张，和旁边一起报的。"""
    flat = lambda k: [v for r in X for v in r.get(k, ())]
    n, fits, lean, off = sum(r["span"] for r in X), sum(r["fits"] for r in X), flat("lean"), flat("miss at")
    return {"看清": {"张": n, "对上了": fits, "超过 10 毫米": sum(r["over"] for r in X), "最长连着超过": max((r["row"] for r in X), default=0), "差": spreads(flat("errs")) | ({"99%": float(np.percentile(flat("errs"), 99))} if fits else {}), "没对上": n - fits, "最长连着没对上": max((r["lost"][0] for r in X), default=0), "一张都没有没对上的局": sum(r["lost"][0] == 0 and r["span"] > 0 for r in X), "留着旧位置的差": spreads(flat("stale"))},
            "歪": {k: spreads([v[i] for v in lean]) for i, k in enumerate(("对出来的", "真的", "两根轴的夹角"))} | {"没对上的看得见几成": spreads([v[2] for v in off]), "没对上的真盘子歪几度": spreads([v[3] for v in off]), "没对上的各是": {k: sum(v[1] == i for v in off) for i, k in enumerate(KIND) if i}},
            "找回来的当张对上了": sum(len(r["back"]) for r in X), "从头对过": sum(r["again"] for r in X), "一张最多几轮": max((r["rounds"] for r in X), default=0), "显存最多": spreads([r["memory"] / 2 ** 20 for r in X])}


def farthest(rows):
    """没对上最久的那一局 → [格, 编号, 连着几张, 头一张是第几张]；一样长取格的次序、编号在前的；没有是 None。"""
    at = [(r["lost"][0], -CELLS.index(r["cell"]), -r["episode"], r) for r in rows if r["lost"][0]]
    r = max(at, key=lambda v: v[:3])[3] if at else None
    return None if r is None else [r["cell"], r["episode"], *r["lost"]]


def report(rows, num=None):
    num, pick = num or rules(), picks()
    at = {(r["batch"], r["cell"], r["arm"], r["episode"]): r for r in rows}
    main = lambda c, w: [r for r in rows if (r["batch"], r["cell"], r["arm"]) == ("main", c, w)]
    pair = lambda c, one, two, key: [(r["start"], int(r[key]) - int(at["main", c, two, r["episode"]][key])) for r in main(c, one)]
    three = lambda key: contrast([pair(c, SHAPE, TRUTH, key) for c in CELLS], pick)
    C = {"一": three("placed"), "二": three("right"), "四": contrast([pair("slide", SHAPE, SEE, "placed")], pick), "五": three("bump")}
    more = {f"{say} 新看图 − 真值 {SAY[c]}": contrast([pair(c, SHAPE, TRUTH, key)], pick) for key, say in (("placed", "放成"), ("right", "说对")) for c in CELLS}
    more |= {"说对 新看图 − 旧看图 拿起才滑": contrast([pair("slide", SHAPE, SEE, "right")], pick)} | {f"{say} 旧看图 − 真值 拿起才滑": contrast([pair("slide", SEE, TRUTH, key)], pick) for key, say in (("placed", "放成"), ("right", "说对"))}
    arms = {f"{SAY[c]} {SAY[w]}": arm(main(c, w), {r["episode"]: r for r in main(c, TRUTH)}, w) for c in CELLS for w in (TRUTH, SHAPE, *((SEE,) if c == "slide" else ()))}
    new = [r for c in CELLS for r in main(c, SHAPE)]
    said, sees = [r for r in new if r["event"] == PLACED], seen_well(new)["看清"]
    won = lambda key: {k: [r["episode"] for r in main("slide", SHAPE) if f(r[key], at["main", "slide", SEE, r["episode"]][key])] for k, f in (("救", lambda a, b: a and not b), ("丢", lambda a, b: b and not a))}
    G, E = [r for r in rows if r["batch"] == "gone"], [r for r in rows if r["batch"] == "none"]
    gone = {"局": len(G), "报放好了": sum(r["event"] == PLACED for r in G), "停对": sum(r.get("stopped", False) for r in G), "没拿起来": sum(r["changed"] is None for r in G), "逐局": [[r["episode"], r["changed"], r["event"], r["steps"], None if r["changed"] is None else r["steps"] - r["changed"], r.get("both"), r.get("opened"), r.get("stopped", False)] for r in G]}
    R = {"六条": C, "别的差": more, "各支": arms, "三格新看图": {"局": len(new), "报了": len(said), "说对": sum(r["right"] for r in new)} | seen_well(new) | {"按名字重找": [sum(r["finds"] for r in new), sum(r["found"] for r in new)], "没对上最久的": farthest(new), "拆": {k: spreads([r["split"][i] for r in new if "split" in r]) for i, k in enumerate(("停下时手上的离真盘子", "那一眼就偏的", "那以后真盘子挪了的"))}},
         "并排": {"说对": won("right"), "放成": won("placed")}, "半路没了": gone, "一开始就没有": {"局": len(E), "没动、报没看到": sum(r["event"] == UNSEEN and r["steps"] == 0 for r in E), "逐局": [[r["episode"], r["event"], r["steps"]] for r in E]}}
    R["报错的"] = [[r["cell"], r["arm"], r["episode"], r["at"], round(r["off"], 3), r["wrong"]] for c in CELLS for w in (TRUTH, SHAPE, SEE) for r in main(c, w) if r["event"] == PLACED and not r["right"]]
    R["判"] = verdict(C, (len(said), sum(r["right"] for r in said)), (sees["对上了"], sees["超过 10 毫米"], sees["最长连着超过"]), (gone["报放好了"], gone["停对"]), num)
    return R


def predictions(R):
    """双方预测逐条判：连着写的都对才算。→ [(谁, 第几条, 说的, 实际, 成立没有)]。"""
    C, V, S, G = R["六条"], R["判"], R["三格新看图"], R["半路没了"]
    d = {k: C[k]["diff"] for k in C}
    hold = lambda v, a, b: Fraction(str(a)) <= v <= Fraction(str(b))
    say = Fraction(100 * S["说对"], S["报了"]) if S["报了"] else Fraction(-1)
    big = Fraction(100 * S["看清"]["超过 10 毫米"], S["看清"]["对上了"]) if S["看清"]["对上了"] else Fraction(100)
    finds = S["按名字重找"][0]
    f, ok = lambda v: f"{float(v):+.2f}", lambda b: "过" if b else "没过"
    two = f"{ok(V['二'])}；报了的里说对 {float(say):.1f}%，说对 {S['说对']} 局，差 {f(d['二'])}"
    three, six = f"{ok(V['三'])}，{float(big):.3f}%", f"{ok(V['六'])}；报“放好了” {G['报放好了']} 局，停对 {G['停对']}"
    clean = V["六"] and G["报放好了"] == 0
    return [("Claude", 1, "第一条过，差在 −1.5～+1.0", f"{ok(V['一'])}，{f(d['一'])}", V["一"] and hold(d["一"], -1.5, 1)), ("Claude", 2, "第二条过；报了的里说对 97.5%～99.9%，说对 575～596 局，差 −2.2～+0.8", two, V["二"] and hold(say, 97.5, 99.9) and 575 <= S["说对"] <= 596 and hold(d["二"], -2.2, 0.8)),
            ("Claude", 3, "第三条过，超过 10 毫米的不到 0.03%", three, V["三"] and big < Fraction("0.03")), ("Claude", 4, "第四条过，差在 −1.0～+2.5", f"{ok(V['四'])}，{f(d['四'])}", V["四"] and hold(d["四"], -1, 2.5)), ("Claude", 5, "第五条过，差在 −1～+1", f"{ok(V['五'])}，{f(d['五'])}", V["五"] and hold(d["五"], -1, 1)),
            ("Claude", 6, "第六条过，报“放好了”0 局，停对的至少 39 局", six, clean and G["停对"] >= 39), ("Claude", 7, "三格新看图，第 0 张以后按名字重找不到 30 次", f"{finds} 次", finds < 30),
            ("Astra", 1, "第一条过，差在 −1.5～+0.5", f"{ok(V['一'])}，{f(d['一'])}", V["一"] and hold(d["一"], -1.5, 0.5)), ("Astra", 2, "第二条过；报了的里说对 97%～100%，说对 570～590 局，差 −3～0", two, V["二"] and hold(say, 97, 100) and 570 <= S["说对"] <= 590 and hold(d["二"], -3, 0)),
            ("Astra", 3, "第三条过，超过 10 毫米的不超过 0.05%", three, V["三"] and big <= Fraction("0.05")), ("Astra", 4, "第四条过，差在 −2～+2", f"{ok(V['四'])}，{f(d['四'])}", V["四"] and hold(d["四"], -2, 2)), ("Astra", 5, "第五条过，差在 −1～+1", f"{ok(V['五'])}，{f(d['五'])}", V["五"] and hold(d["五"], -1, 1)),
            ("Astra", 6, "第六条过，报“放好了”0 局，停对的 38～40 局", six, clean and 38 <= G["停对"] <= 40), ("Astra", 7, "三格新看图，第 0 张以后按名字重找不到 40 次", f"{finds} 次", finds < 40)]


if __name__ == "__main__":
    r, X = rules(), registered()
    assert st.sha_of(design()) == SHA and Counter(x["batch"] for x in X) == {"main": 1400, "gone": 40, "none": 10, "check": 30, "old": 30, "time": 10} and len({x["path"] for x in X}) == 1520 and sum(x["old"] is not None for x in X) == 30
    assert longest([0, 1, 1, 0, 1, 1]) == (2, 1) and longest([]) == (0, None) and np.isclose(between(matrix([np.sin(0.05), 0, 0, np.cos(0.05)]) @ UP, UP), np.degrees(0.1), atol=1e-12)
    print({k: v for k, v in vars(r).items() if k != "w"})
