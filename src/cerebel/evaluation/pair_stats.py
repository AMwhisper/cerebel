"""碗也靠看（Y）· 核对和报表这边（设计见 docs/gen2/pair.md 第 5～8 节和登记）。只用 numpy、标准库和 W 的 see_stats.py（那份也只用这两样）；不载入接线、眼睛、中间层和跑批那份数：清单、门槛都从设计原文和登记里读。

    num = rules(); X = registered()                 # 写死的数；清单：哪一批、哪一格、哪一支、几号，在哪个文件，对照是哪一份
    sourced、as_same、placed_right、only_moved、slid_right、twice_right ……      # 一局的核对：遇到不对的不提前返回
    r = brief(rec, x, num); R = report(rows, num)   # 一局数成一行；全部的数，R["判"] 是五条判据和该走哪一步，只给结论，不打开任何东西
    gate_one(rows, late, num)                       # 关一的六样：每样过没过，连同数和分母
"""
import re
from collections import Counter
from fractions import Fraction
from functools import cache
from pathlib import Path

import numpy as np

from cerebel.evaluation import see_stats as st

DOC = Path(__file__).resolve().parents[3] / "docs/gen2/pair.md"
SHA, BYTES, TITLE = "c8a31136fe33367e155b15c9fbd16f27f311bff7581fe38ba42715db644c269c", 22395, "# 碗也靠看（Y）· 设计草稿（第 3 稿）"
CELLS, TRUTH, IDEAL, PAIR, FED = ("here", "bowl", "reach", "moved", "slide"), "truth", "ideal", "pair", "fed"
WHAT, THING = ("bowl", "plate"), ("碗", "盘子")
SAY = {"here": "原位", "bowl": "碗开局就挪", "reach": "去抓的路上碗滑开", "moved": "盘子开局就挪", "slide": "拿起才滑盘子", TRUTH: "真值", IDEAL: "完美的眼睛", PAIR: "看图", FED: "喂真值"}
KIND = ("对上了", "没找到", "不在了", "点太少", "没对上")
OUT, X_OUT = "runs/gen2_pair", "runs/gen2_shape"
PLACED, SILENT, UNSEEN, VANISHED = st.PLACED, st.SILENT, ("没看到碗", "没看到盘子"), ("碗不见了", "盘子不见了")
WHY = st.WHY
BOWL, PLATE = st.BOWL, st.PLATE
SEED_DRAW, SEED_ANGLE, HOP, START = 20280402, 20280401, 0.05, 800
AT = {BOWL: (slice(10, 13), slice(51, 57)), PLATE: (slice(31, 34), slice(69, 75))}      # 整份状态里的位置、速度在哪几栏
STAGE = ("拿起来以前", "拿在手里", "张爪以后")
active, flat_mm, spreads, contrast, load = st.active, st.flat_mm, st.spreads, st.contrast, st.load
solid_mm = lambda a, b: 1000 * float(np.linalg.norm(np.asarray(a) - b))


def text():
    return DOC.read_text()


def design():
    raw = DOC.read_bytes()
    a = raw.index(TITLE.encode())
    return raw[a:a + BYTES]


class Rules:
    """W 的那几个数照 W 的登记；Y 的从设计第 4～8 节和登记读。"""

    def __init__(self):
        d, t, w = design().decode(), text(), st.rules()
        self.w, self.hold, self.beat = w, w.hold, w.beat
        got = lambda p, s=d: re.search(p, s).groups()
        row = lambda k: next(x for x in d.split("\n") if x.startswith(f"| {k}、"))
        minus = lambda p, x: st.minus(re.search(p, x).group(1))
        self.lines = {"一": minus(r"下界 > (−\d+) 个百分点", row("一")), "二": minus(r"下界 > (−\d+)。三样都要", row("二")), "四": minus(r"上界 < (\+\d+) \|", row("四"))}
        share, self.many, self.of = map(int, got(r"至少 (\d+)%（一次都没报算没过）；至少 (\d+)/(\d+)；", row("二")))
        off, part, run = got(r"超过 (\d+) 毫米的，碗、盘子分开数 \| 各不超过 ([\d.]+)%，而且没有一局连着 (\d+) 张", row("三"))
        self.share, self.off, self.part, self.run = Fraction(share, 100), int(off), Fraction(part) / 100, int(run)
        self.stop = int(got(r"报“放好了”的 0 局；停对的各至少 (\d+) 局", row("五"))[0])
        self.plain, self.search = map(int, got(r"平常 (\d+) 毫秒，要找的那张 (\d+) 毫秒"))
        self.lost = int(got(r"末尾连着至少 (\d+) 份都不是“对上了”")[0])
        # 关一
        self.seen = int(got(r"两样开局都看清的至少 (\d+) 局")[0])
        self.loose = Fraction(int(got(r"超过 10 毫米的不超过 \*\*(\d)%\*\*")[0]), 100)
        self.grip = Fraction({"九": 9}[got(r"碗对上了的至少(.)成")[0]], 10)
        self.wrong = int(got(r"会停错的不超过 (\d) 局")[0])
        self.behind = Fraction(int(got(r"晚于钟的不超过 (\d)%")[0]), 100)
        self.ideal = st.minus(got(r"完美的眼睛 − 真值，放成、说对，下界都 > (−\d+)")[0])
        self.under = {k: tuple(map(st.minus, v)) for k, v in {BOWL: got(r"桌子底下 \((0\.05), (0), (−0\.0015)\)", t), PLATE: got(r"藏盘子的地方照 W：\((0\.05), (0), (0\.0026)\)", t)}.items()}
        self.drop = int(got(r"gone_bowl：第 (\d+) 步执行命令以前", t)[0])
        self.slack = {"差": 0.1, "挨着": 2.0}
        assert self.of == 500 and f"default_rng({SEED_DRAW})" in d and f"default_rng({SEED_ANGLE}).random((100, 2, 20))" in t and "差不到 0.1 毫米" in t and "许它变 2 毫米" in t


@cache
def rules():
    return Rules()


def registered():
    """照登记 a 的原文推 → [{batch, cell, arm, episode, path, old}]。old：该整局逐位对的 X 的那一份，没有的是 None。"""
    t, span = text(), lambda s: list(range(int(s[0]), int(s[1]) + 1))
    got = lambda p: span(re.search(p, t).groups())
    main, fed = got(r"main：编号 (\d+)～(\d+)，五格的 truth、ideal、pair，1,500"), got(r"check：五格的 fed，(\d+)～(\d+)，100")
    gone, none = got(r"gone_bowl、gone_plate：here 的 pair，(\d+)～(\d+)，各 40"), got(r"none_bowl、none_plate：here 的 pair，(\d+)～(\d+)，各 10")
    old, time = got(r"old：here、moved、slide 的 truth，(\d+)～(\d+)，30"), got(r"time：here 的 pair，(\d+)～(\d+)，单进程，10")
    out = [("main", c, w, e) for c in CELLS for w in (TRUTH, IDEAL, PAIR) for e in main] + [("check", c, FED, e) for c in CELLS for e in fed]
    out += [(f"gone_{w}", "here", PAIR, e) for w in WHAT for e in gone] + [(f"none_{w}", "here", PAIR, e) for w in WHAT for e in none]
    out += [("old", c, TRUTH, e) for c in ("here", "moved", "slide") for e in old] + [("time", "here", PAIR, e) for e in time]
    return [{"batch": b, "cell": c, "arm": w, "episode": e, "path": f"{b}/steps/{c}_{w}_ep{e:03d}.npz", "old": f"{X_OUT}/main/steps/{c}_truth_ep{e:03d}.npz" if b == "old" else None} for b, c, w, e in out]


def vector_of(x):
    """滑的向量该从哪一局读；不滑的没有。新编号的写登记的那个目录。"""
    if x["cell"] not in ("reach", "slide"):
        return None
    return f"{X_OUT if x['batch'] == 'old' else OUT}/main/steps/{'bowl' if x['cell'] == 'reach' else 'moved'}_truth_ep{x['episode']:03d}.npz"


@cache
def directions():
    return 2 * np.pi * np.random.default_rng(SEED_ANGLE).random((100, 2, 20))


@cache
def old_directions():
    """X 的表：老编号的盘子开局就挪。"""
    return 2 * np.pi * np.random.default_rng(20280301).random((200, 10))


eyed = lambda x: x["arm"] in (PAIR, FED)
by_eye = lambda x: x["arm"] in (PAIR, IDEAL)


# ======================================================================
# 一局：核对
# ======================================================================
def sourced(rec, x, plan):
    """这个文件该是哪一局：编号、种子、起点、提交、模型、镜像的设施、长度，编码共用没有和定下来的一样，送给眼睛的手就是环境那一步报的 → 问题。"""
    m, e = rec["meta"], x["episode"]
    want = {"batch": x["batch"], "cell": x["cell"], "arm": x["arm"], "episode": e, "seed": 309000 + e, "start": e % st.STARTS, "instr": 9, "scene": 8, "file": x["path"].split("/", 1)[1], "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "layout": {"bowl": "thing", "moved": "goal"}.get(x["cell"], "here"), "way": "again", "vector": vector_of(x),
            "slide": {"reach": "thing", "slide": "goal"}.get(x["cell"]), "after": {"reach": 10, "slide": 0}.get(x["cell"]), "hide": x["batch"].split("_")[1] if "_" in x["batch"] else None}
    bad = [f"{k} 不对" for k, v in want.items() if m.get(k, "没有") != v]
    T, H = active(rec), 0 if m["event"]["kind"] == SILENT or not active(rec) else st.STAY
    bad += [] if len(rec["flat"]) == T + H + 1 and len(rec["hand_k"]) == T + 1 else ["长度"]
    if eyed(x) != ("eye_a" in rec) or by_eye(x) != ("mid_obj_pos" in rec) and T:
        bad.append("该开眼睛的没开，或者不该开的开了")
    if "eye_a" in rec:
        bad += [] if all(np.array_equal(rec[f"{w}_n"], np.arange(T + 1)) for w in WHAT) and len(rec["eye_a"]) == T + 1 else ["张数"]
        a, b = ({n: (p.tolist(), q.tolist()) for n, p, q in zip(rec[f"{w}_names"], rec[f"{w}_pos"], rec[f"{w}_quat"])} for w in ("fixture", "mirror"))
        bad += [] if a == b else ["镜像的设施"]
        bad += [] if all(np.array_equal(rec[f"{w}_real"], rec["flat"][:T + 1, AT[i][0]]) for w, i in zip(WHAT, (BOWL, PLATE))) else ["镜像刷新以后的碗、盘子不是整份状态里的"]
        bad += [] if np.array_equal(rec["eye_hand"], np.concatenate([rec[f"state_{k}"][:T + 1] for k in ("eef_pos", "eef_quat", "gripper_qpos")], 1)) else ["送给眼睛的手不是那一步报的"]
        bad += [] if m["eye"].get("share") is plan["share"] and m["eye"].get("free") is True else ["编码共用没有、旧图放没放掉，和定下来的不一样"]
    return bad


def as_same(rec, old):
    """第 1 条：老编号和 X 的真值那支，整局（含停住的 20 步）逐位相同。"""
    keys = (("整份状态", "flat"), ("实发的命令", "action_cmd"), ("策略给的命令", "walk_raw"), ("加过账的命令", "action_policy"), ("采样的步", "sampled"), ("收到的状态", "given"), ("规则乙", "rule_count"), ("裁判", "judge"))
    bad = [w for w, k in keys if not np.array_equal(rec[k], old[k], equal_nan=rec[k].dtype.kind == "f")]
    noise = lambda r: [[s["step"], s["hist"], s["noise"]] for s in r["meta"]["samples"]]
    return bad + ([] if noise(rec) == noise(old) and noise(rec) else ["随机数"]) + ([] if all(rec["meta"][k] == old["meta"][k] for k in ("event", "others", "changed")) else ["报的事"])


def received(rec, x, places):
    """中间层每一步真正收到的七项：手自己的 = 环境报的；别的，看真值的 = 真的，听眼睛的 = 存下的那一份，而且奶酪、酒瓶、标记点、开度逐位等于老地方（碗、盘子那两行由复算那份从报告推）→ (哪几步不同, 几步)。"""
    T = len(rec["given"])
    S = {k: rec[f"state_{k}"][:T] for k in st.KEYS}
    wrong = set()
    if by_eye(x):
        M = {k: rec[f"mid_{k}"] for k in ("obj_pos", "obj_quat", "site_pos", "fixture_qpos")}
        if any(len(v) != T for v in M.values()):
            return list(range(T)), T
        S |= M
        for k, rows in (("obj_pos", st.OTHERS), ("obj_quat", st.OTHERS), ("site_pos", slice(None)), ("fixture_qpos", slice(None))):
            old = np.array(places[k], float)[list(rows) if isinstance(rows, tuple) else rows]
            mine = M[k][:, list(rows)] if isinstance(rows, tuple) else M[k]
            wrong |= {n for n in range(T) if not np.array_equal(mine[n], old)}
    return sorted(wrong | {n for n in range(T) if rec["given"][n].tolist() != [st.digest(S[k][n]) for k in st.KEYS]}), T


def told_right(rec, x):
    """送给眼睛的只有图、深度、标定、名字、手自己的三样，开头另有外框和参考点；它的进程里没有不该有的模块；开的是 Y 的眼睛。"""
    m, want = rec["meta"], {"begin boxes centres fovy mat names pos size targets": 1, "see depth grip hand_pos hand_quat rgb": len(rec["eye_a"])}
    return ([] if m["sent"] == want else [f"送过的不对：{sorted(m['sent'])}"]) + ([] if m["eye"]["barred"] == [] and m["last"]["barred"] == [] and m["eye"]["find"] == "gdino" and m["eye"].get("pair") is True else ["眼睛的进程里有不该有的模块，或者不是那一种"])


def uses_eye(rec, x):
    """看图真的在用眼睛：碗、盘子那两行换过，状态写的是那五种名字，五种以外的没有 → (问题, 换过的几步)。"""
    m, bad = rec["meta"], []
    bad += [] if m["kinds"] == {str(i): k for i, k in enumerate(KIND)} else ["状态写的不是那五种名字"]
    bad += [] if all(rec[f"{w}_why"].min() >= 0 and rec[f"{w}_why"].max() <= 4 and np.array_equal(rec[f"{w}_why"] == 0, rec[f"{w}_fresh"]) for w in WHAT) else ["出现了五种以外的状态"]
    if m["event"]["kind"] == PLACED:
        bad += [] if m["event"].get("state") == [KIND[0]] * 2 else ["报的时候写的不是两样都对上了"]
    if "mid_obj_pos" not in rec:
        return bad, 0
    M, n = rec["mid_obj_pos"], len(rec["mid_obj_pos"])
    same = int(sum(np.array_equal(M[i, r], rec["state_obj_pos"][i, r]) for i in range(n) for r in (BOWL, PLATE)))
    return bad + ([f"有 {same} 处收到的就是真的"] if same else []), n


def placed_right(rec, x):
    """开局就挪：候选方向是表里同编号、那一样的那一行，照次序试，试成的那个就是登记的；别的格不挪。"""
    p, c, e = rec["meta"]["placed"], x["cell"], x["episode"]
    if c not in ("bowl", "moved"):
        return [] if p["moved"] is None and p["offset"] == [0.0, 0.0] and not p["tries"] else ["不该挪的挪了"]
    row = (old_directions()[e - 400] if x["batch"] == "old" else directions()[e - START][int(c == "moved")]).tolist()
    tries, a = p["tries"], p["tries"][-1]["angle"] if p["tries"] else 0.0
    ok = tries and [t["angle"] for t in tries] == row[:len(tries)] and all(t["why"] for t in tries[:-1]) and tries[-1]["why"] is None and p["moved"] == ("akita_black_bowl_1" if c == "bowl" else "plate_1") and p["offset"] == (HOP * np.array([np.cos(a), np.sin(a)])).tolist()
    return [] if ok else ["挪的方向不是表里的那一个"]


def only_moved(rec, x, here, num):
    """开局就挪的第 0 帧和同编号原位的比：挪的那样水平多出来的正好是登记的那段，别的不动，都差不到 0.1 毫米；原位时正挨着它的，许变 2 毫米 → (问题, 挨着的 [编号, 哪一样, 挨着什么, 变了几毫米])。"""
    i, p = BOWL if x["cell"] == "bowl" else PLATE, rec["meta"]["placed"]
    D = 1000 * (rec["state_obj_pos"][0] - here["state_obj_pos"][0])
    D[i, :2] -= 1000 * np.array(p["offset"])
    touch = {a: b for a, b in here["meta"]["placed"]["beside"].items() if b}
    close = {BOWL, PLATE} if touch else set()                       # 能挪的就这两样；挨着就是碗靠着盘子
    bad, told = [], []
    for k in range(4):
        far = max(float(np.hypot(*D[k, :2])), abs(float(D[k, 2])))
        bad += [] if far < (num.slack["挨着"] if k in close else num.slack["差"]) else [f"第 {k} 样多动了 {far:.2f} 毫米"]
        told += [[x["cell"], x["episode"], THING[(BOWL, PLATE).index(k)], "、".join(touch.get("akita_black_bowl_1" if k == BOWL else "plate_1", [])), round(far, 3)]] if k in close else []
    return bad, told


def lifts(rec, x):
    """真的拿起来、那以后头一次张爪、头一次合爪：照场景真的状态和执行过的命令另推；中间层认的拿起来、那以后头一次张爪：照它收到的碗另推。都是步号，没有的是 None → {真的: (拿起, 张, 合), 认的: (拿起, 张)}。"""
    g, G, T = rec["action_cmd"][:, 6], rec["state_gripper_qpos"], active(rec)
    wide = G[:, 0] - G[:, 1] >= 0.002

    def one(z, last):
        up = next((n for n in range(1, last + 1) if g[n - 1] > 0 and z[n] - z[0] > 0.03 and wide[n]), None)
        return up, None if up is None else next((n for n in range(up + 1, last + 1) if g[n - 1] < 0), None)
    real = one(rec["state_obj_pos"][:, BOWL, 2], len(g))
    mine = one((rec["mid_obj_pos"] if by_eye(x) else rec["state_obj_pos"])[:, BOWL, 2], T)
    return {"真的": (*real, next((n for n in range(1, len(g) + 1) if g[n - 1] > 0), None)), "认的": mine}


def twice_right(rec, x):
    """两个“拿起来”、两个“头一次张爪”分别另推，和记下来的相同。"""
    a, m = lifts(rec, x), rec["meta"]
    return ([] if a["真的"] == (m["lift"], m["let"], m["shut"]) else [f"场景认的：推出来 {a['真的']}，记的 {(m['lift'], m['let'], m['shut'])}"]) + ([] if a["认的"] == (m["changed"], m["opened"]) else [f"中间层认的：推出来 {a['认的']}，记的 {(m['changed'], m['opened'])}"])


def slid_right(rec, x, offset):
    """滑：登记的向量 = 同编号登记的那一个，没滑成的也核；真的滑了哪几步由执行过的命令另推；每一段的位移等于向量的十分之一，别的不动 → (问题, 几段)。去抓的：第 11～20 步，合过爪就不再滑（合的那一步还滑）。拿着走的照 X。"""
    m, s, N = rec["meta"], rec["meta"]["slid"], len(rec["action_cmd"])
    lift, let, shut = lifts(rec, x)["真的"]
    piece = np.array([offset[0], offset[1], 0.0]) / 10
    bad = [] if s["piece"] == piece.tolist() and m["offset"] == offset else ["滑的向量不是登记的那一个"]
    first, stop, i = (11, shut, BOWL) if x["cell"] == "reach" else ((lift or 0) + 1, let, PLATE)
    want = [n for n in range(first, first + 10) if n <= N and (stop is None or n <= stop)] if x["cell"] == "reach" or lift else []
    bad += [] if s["lift"] == lift and s["pieces"] == len(want) and rec["slide_step"].tolist() == want and np.array_equal(np.flatnonzero(rec["slide_on"]) + 1, want) else [f"滑的步：该是 {want}，记的是 {rec['slide_step'].tolist()}"]
    if want and len(rec["slide_before"]) == len(want):
        a, (pos, vel) = rec["slide_before"], AT[i]
        moved = a.copy()
        moved[:, pos] += piece
        moved[:, vel] = 0.0
        bad += [] if np.array_equal(a, rec["flat"][np.array(want) - 1]) and np.array_equal(rec["slide_after"], moved) else ["有一段的位移不是向量的十分之一，或者别的也动了"]
    return bad, len(want)


def hidden(rec, x, num):
    """半路没了：该藏的那一步，执行命令以前，一次放到桌子底下，别的一个数没动；以后不动，画面里一个像素都没有 → 问题。碗在第 DROP 步，盘子在真的拿起来的下一步；没拿起来的不藏。"""
    what = x["batch"].split("_")[1]
    i, at = BOWL if what == "bowl" else PLATE, rec["slide_step"].tolist()
    when = num.drop if what == "bowl" else None if rec["meta"]["lift"] is None else rec["meta"]["lift"] + 1
    if when is None or when > len(rec["action_cmd"]):
        return [] if not at else ["不该藏却藏了"]
    if at != [when]:
        return [f"该在第 {when} 步藏，藏在 {at}"]
    a, b, (pos, vel) = rec["slide_before"][0], rec["slide_after"][0], AT[i]
    want = a.copy()
    want[pos], want[vel] = num.under[i], 0.0
    bad = [] if np.array_equal(a, rec["flat"][when - 1]) and np.array_equal(b, want) else ["藏的时候别的也变了，或者地方不对"]
    p = rec["state_obj_pos"][when:, i]
    bad += [] if 1000 * np.linalg.norm(p - p[-1], axis=1).max() < 1 else ["藏了以后还在动"]
    return bad + ([] if not rec[f"{what}_truth"][when:].any() else ["画面里还有"])


def never_moved(rec, x):
    """一开始就没有的：一步都没有动，报的是没看到那一样，那一样画面里一个像素都没有。"""
    i = WHAT.index(x["batch"].split("_")[1])
    ok = rec["meta"]["event"] == {"kind": UNSEEN[i], "step": 0} and len(rec["flat"]) == 1 and "action_cmd" not in rec and rec[f"{WHAT[i]}_why"][0] != 0 and not rec[f"{WHAT[i]}_truth"].any()
    return [] if ok else ["动了，或者报的不对，或者画面里还有"]


def behind(rec, num):
    """钟：当场量的（两样一起）从 0 排队，看完的时刻 > 50 × 到手步 才算晚 → (晚的几张, 第 0 张以后几张)。"""
    return st.behind({"eye_sec": rec["eye_sec"], "eye_still": np.zeros(len(rec["eye_sec"])), "eye_a": rec["eye_a"]}, num.w)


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


def twist(R):
    """去掉歪以后，绕竖轴还转了几度：先把竖轴用最小的转动转回去，再看横的那根轴。"""
    a = R[:, 2]
    q = np.array([a[1], -a[0], 0.0, 1 + a[2]])
    flat = matrix(q) @ R
    return float(np.degrees(np.arctan2(flat[1, 0], flat[0, 0])))


def longest(flags):
    """最长的一段连着的真 → (几个, 从第几个起)；一样长取在前的；没有是 (0, None)。"""
    best, at, run = 0, None, 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run > best:
            best, at = run, i - run + 1
    return best, at


def stage_of(n, lift, let):
    """第 n 张在哪个阶段：真的拿起来那一步（含）以前、拿在手里、真的张爪那一步（含）以后。"""
    return 0 if lift is None or n <= lift else 1 if let is None or n < let else 2


def tails(rec, x):
    """关一第 4 样：照存下的到手步、这一局自己的 changed 和头一次张爪，每一步数末尾各连着几份没对上 → (会停在第几步、报哪一样，不会停是 None, 还在查的那些步里，碗、盘子各最长连着几份)。"""
    T, a, K, opened = active(rec), rec["eye_a"], [rec[f"{w}_why"] for w in WHAT], rec["meta"]["opened"]
    stop, k, most = None, 0, [0, 0]
    for n in range(1, T + 1):
        while k + 1 < len(a) and a[k + 1] <= n:
            k += 1
        if opened is not None and n >= opened:
            break
        tail = [next((j for j in range(k) if w[k - j] == 0), k) for w in K]
        most = [max(a, b) for a, b in zip(most, tail)]
        hit = [i for i, v in enumerate(tail) if v >= rules().lost]
        stop = stop or ([n, VANISHED[hit[0]]] if hit else None)
    return stop, most


def brief(rec, x, num=None):
    num, m, T = num or rules(), rec["meta"], active(rec)
    ev, O, Q = m["event"], rec["state_obj_pos"], rec["state_obj_quat"]
    lift, let = m.get("lift"), m.get("let")
    r = {"batch": x["batch"], "cell": x["cell"], "arm": x["arm"], "episode": x["episode"], "start": x["episode"] % st.STARTS, "steps": T, "event": ev["kind"], "changed": m["changed"], "lift": lift, "bump": st.knocked(rec), "placed": False, "first": None, "right": False, "wrong": WHY[1], "at": None}
    if T:
        won = rec["judge"][:, 0]
        hit = np.flatnonzero(won[:T])
        r |= {"placed": bool(len(hit)), "first": int(hit[0]) + 1 if len(hit) else None, "end": flat_mm(O[-1, BOWL], O[-1, PLATE])}
        if ev["kind"] == PLACED:
            r |= {"at": T, "right": bool(won[T - 1] and won[-1] and not rec["judge"][-1, 1:].any()), "off": flat_mm(O[T, BOWL], O[T, PLATE]), "wait": int(rec["rule_count"][T]) - num.hold}
            r["wrong"] = None if r["right"] else WHY[3] if not won[T - 1] else WHY[4] if not won[-1] else WHY[5]
        else:
            r["wrong"] = WHY[0] if ev["kind"] in VANISHED else WHY[2] if r["placed"] else WHY[1]
        c = m["changed"]
        shut = np.flatnonzero(~rec["again_open"][:c])               # 去抓的那道门：换目标以前头一次关上；换的那一步是另一道门
        r["door"] = int(shut[0]) + 1 if len(shut) and (c is None or shut[0] + 1 < c) else None
        if lift is not None:                                        # 抓的地方：真的拿起来那一刻，碗离手水平多少；那时一共多走了多少
            r |= {"grab": [float(v) for v in 1000 * (O[lift, BOWL, :2] - rec["state_eef_pos"][lift, :2])], "paid": 1000 * float(np.hypot(*rec["walk_S"][min(lift, T) - 1]))}
    if by_eye(x) and T:                                             # 中间层手上的碗，离那一刻真的碗
        gap = [solid_mm(rec["mid_obj_pos"][n, BOWL], O[n, BOWL]) for n in range(T + 1)]
        hold = rec["hand_held"]
        r |= {"carry": [g for g, h in zip(gap, hold) if h], "free": [g for g, h in zip(gap, hold) if not h], "early": int((hold & (rec["hand_of"][:, 0] < (m["changed"] or 0))).sum()),
              "dish": [solid_mm(rec["mid_obj_pos"][n, PLATE], O[n, PLATE]) for n in range(T + 1)]}
    if eyed(x):
        r |= {"memory": m["last"]["memory"], "looked": int(sum(any(rec[f"{w}_looked"][n] for w in WHAT) for n in range(1, T + 1)))}
        for w, i in zip(WHAT, (BOWL, PLATE)):
            kind, real, n0 = rec[f"{w}_why"], rec[f"{w}_real"], matrix(Q[0, i]).T
            span = np.arange(1, T + 1)
            fit = kind[span] == 0
            off = np.array([solid_mm(rec[f"{w}_pos"][n], real[n]) for n in span])
            turn = {n: matrix(Q[n, i]) @ n0 for n in span}
            most, at = longest(~fit)
            bad = [stage_of(n, lift, let) for n in span[~fit]]
            r[w] = {"kinds": np.bincount(kind, minlength=5).tolist(), "finds": int(rec[f"{w}_looked"][1:].sum()), "found": int(rec[f"{w}_found"][1:].sum()), "fits": int(fit.sum()), "errs": off[fit].tolist(), "over": int((off[fit] > num.off).sum()), "row": longest(fit & (off > num.off))[0], "lost": [most, None if at is None else int(span[at])],
                    "stage": [sum(s == k for s in bad) for k in range(3)], "fit": rec[f"{w}_fit"][span[fit]].tolist(), "unseen": rec[f"{w}_unseen"][span[fit]].tolist(), "start": [int((rec[f"{w}_start"][span[fit]] == k).sum()) for k in range(3)], "gone": rec[f"{w}_gone"].tolist(),
                    "lean": [between(rec[f"{w}_turn"][n][:, 2], turn[n][:, 2]) for n in span[fit]], "true twist": twist(turn[T]) if T else None,
                    "drift": [abs((twist(rec[f"{w}_turn"][n]) - twist(turn[n]) + 180) % 360 - 180) for n in span[fit]]}
        r["clear"] = [bool(rec[f"{w}_why"][0] == 0) for w in WHAT]
        if lift is not None:                                        # 关一第 3 样：真的拿起来以后、真的头一次张爪以前
            last = min(T, (let or T + 1) - 1)
            r["in hand"] = [int((rec["bowl_why"][lift + 1:last + 1] == 0).sum()), max(last - lift, 0)]
        r["stop"], r["tail"] = tails(rec, x) if x["arm"] == FED else (None, None)
    if x["batch"].startswith("gone") and T:
        g, what = rec["action_cmd"][:, 6], x["batch"].split("_")[1]
        both, stayed = bool(rec["judge"][-1, 1] and rec["judge"][-1, 2]), len(g) - T == st.STAY
        if what == "bowl":
            clean = not (g > 0).any()
            r |= {"clean": bool(clean), "stopped": bool(ev["kind"] == VANISHED[0] and stayed and clean)}
        else:
            clean = lift is not None and not (g[lift:] < 0).any()
            r |= {"clean": bool(clean), "both": both, "stopped": bool(ev["kind"] == VANISHED[1] and stayed and both and clean)}
    return r


# ======================================================================
# 判据、关一
# ======================================================================
def picks():
    return np.random.default_rng(SEED_DRAW).integers(0, st.STARTS, (st.DRAWS, st.STARTS))


GO = {True: "五条都过：“拿起碗，放到盘子上”这一句，从图走到底，可以当三层演示的候选，和 U 的结果合起来另写设计，另行批准",
      False: "有一条没过：停下，逐条列原因，不从别的条过了去推它，不加局，不改线。先看完美的眼睛那一支：它也差，差在晚一步、不给的那些；它不差，差在看"}


def verdict(C, said, third, gone, num=None):
    """C：{"一": 区间, "二": …, "四": …}；said = (报了“放好了”的局数, 其中说对的)，五格直接相加；third = [碗, 盘子] 各 (对上了几张, 其中超过 10 毫米几张, 最长连着几张)；gone = [碗, 盘子] 各 (报“放好了”的局数, 停对的局数)。端点碰线算没过；“至少”“0 局”“不超过”照数比，含等号。"""
    num = num or rules()
    two = [said[0] > 0 and Fraction(said[1], said[0]) >= num.share, said[1] >= num.many, C["二"]["lo"] > num.lines["二"]]
    three = [[n > 0 and Fraction(over, n) <= num.part, n > 0 and row < num.run] for n, over, row in third]
    five = [a == 0 and b >= num.stop for a, b in gone]
    V = {"一": bool(C["一"]["lo"] > num.lines["一"]), "二": all(two), "二 分": [bool(v) for v in two], "三": all(all(v) for v in three), "三 分": [[bool(v) for v in w] for w in three], "四": bool(C["四"]["hi"] < num.lines["四"]), "五": all(five), "五 分": [bool(v) for v in five]}
    every = all(V[k] for k in "一二三四五")
    return V | {"都过": every, "说": GO[every]}


def paired(rows, one, two, key, cells=CELLS):
    """同编号配对：[(起点, 差)] 一格一串。"""
    at = {(r["cell"], r["arm"], r["episode"]): r for r in rows if r["batch"] == "main"}
    return [[(r["start"], int(r[key]) - int(at[c, two, r["episode"]][key])) for r in rows if (r["batch"], r["cell"], r["arm"]) == ("main", c, one)] for c in cells]


def third_of(X):
    """第三条数的：[碗, 盘子] 各 (对上了几张, 超过 10 毫米几张, 最长连着几张)。"""
    return [(sum(r[w]["fits"] for r in X), sum(r[w]["over"] for r in X), max((r[w]["row"] for r in X), default=0)) for w in WHAT]


def gate_one(rows, late, num=None):
    """关一。late：(晚于钟的几张, 一共几张)。→ [(哪一样, 过没过, 数和分母)]，次序照设计第 5 节。"""
    num, F = num or rules(), [r for r in rows if r["arm"] == FED]
    third, grip, pick = third_of(F), [sum(v) for v in zip(*(r["in hand"] for r in F if "in hand" in r))] or [0, 0], picks()
    C = {k: contrast(paired(rows, IDEAL, TRUTH, k), pick) for k in ("placed", "right")}
    stops = [[r["cell"], r["episode"], *r["stop"]] for r in F if r["stop"]]
    clear = sum(all(r["clear"]) for r in F)
    items = [("两样开局都看清", clear >= num.seen, {"看清": clear, "局": len(F)}),
             ("对上了的里，离真的超过 10 毫米的", all(n > 0 and Fraction(over, n) <= num.loose for n, over, _ in third), {t: {"超过": over, "对上了": n} for t, (n, over, _) in zip(THING, third)}),
             ("碗拿在手里时，对上了的", grip[1] > 0 and Fraction(*grip) >= num.grip, {"对上了": grip[0], "张": grip[1], "没拿起来": [[r["cell"], r["episode"]] for r in F if "in hand" not in r]}),
             ("照存下的报告重放，会停错的", len(stops) <= num.wrong, {"会停错": stops, "局": len(F), "末尾最长连着几份没对上": {t: dict(sorted(Counter(r["tail"][i] for r in F).items())) for i, t in enumerate(THING)}}),
             ("计时，晚于钟的", late[1] > 0 and Fraction(*late) <= num.behind, {"晚": late[0], "张": late[1]}),
             ("完美的眼睛 − 真值，放成、说对", all(c["lo"] > num.ideal for c in C.values()), {"放成": C["placed"], "说对": C["right"]})]
    return [(a, bool(b), c) for a, b, c in items]


# ======================================================================
# 报表
# ======================================================================
def thing(X, w):
    """一样东西在一堆局里：第三条数的，和只描述的。"""
    flat, errs = lambda k: [v for r in X for v in r[w][k]], [v for r in X for v in r[w]["errs"]]
    add = lambda k: np.sum([r[w][k] for r in X], 0).tolist() if X else None
    return {"张": sum(r["steps"] for r in X), "对上了": len(errs), "超过 10 毫米": sum(r[w]["over"] for r in X), "最长连着超过": max((r[w]["row"] for r in X), default=0), "差": spreads(errs) | ({"99%": float(np.percentile(errs, 99))} if errs else {}), "状态": dict(zip(KIND, add("kinds"))), "最长连着没对上": max((r[w]["lost"][0] for r in X), default=0), "没对上的在哪个阶段": dict(zip(STAGE, add("stage"))),
            "对得上几成": spreads(flat("fit")), "没见过的占几成": spreads(flat("unseen")), "用了哪个起点": dict(zip(("上一次的", "跟着手动", "从头"), add("start"))), "去掉手的点": spreads(flat("gone")), "按名字重找": [sum(r[w]["finds"] for r in X), sum(r[w]["found"] for r in X)],
            "歪差几度": spreads(flat("lean")), "绕竖轴真的转了": spreads([r[w]["true twist"] for r in X if r[w]["true twist"] is not None]), "绕竖轴量出来的飘了": spreads(flat("drift"))}


def arm(X, twins, w):
    """一格一支。twins：同一格真值那支，{编号: 行}。"""
    said = [r for r in X if r["event"] == PLACED]
    d = {"局": len(X), "放成": sum(r["placed"] for r in X), "报了": len(said), "说对": sum(r["right"] for r in X), "误停": [[r["episode"], r["event"], r["steps"]] for r in X if r["event"] in VANISHED], "没动": [r["episode"] for r in X if r["event"] in UNSEEN], "没拿起来": [r["episode"] for r in X if r["lift"] is None], "碰倒别的": sum(r["bump"] for r in X), "没说对": {k: sum(r["wrong"] == k for r in X) for k in WHY}, "放成了没报": sum(r["placed"] and r["event"] != PLACED for r in X),
         "报在第几步": spreads([r["at"] for r in said]), "谓词头一次成立": spreads([r["first"] for r in X]), "碗最后离真盘子": spreads([r.get("end") for r in X]), "去抓的门关在第几步": spreads([r.get("door") for r in X]), "拿起来时一共多走了": spreads([r.get("paid") for r in X])}
    if w == TRUTH:
        return d
    both = lambda f: [f(r, twins[r["episode"]]) for r in X if r["lift"] is not None and twins[r["episode"]]["lift"] is not None]
    d |= {"抓的地方和真值那支差": spreads(both(lambda a, b: float(np.hypot(*np.subtract(a["grab"], b["grab"]))))), "比真值那支晚几步拿起来": spreads(both(lambda a, b: a["lift"] - b["lift"])), "中间层比真的晚几步认": spreads([r["changed"] - r["lift"] for r in X if r["lift"] is not None and r["changed"] is not None]),
          "手上的碗": {"拿在手里": spreads([v for r in X for v in r.get("carry", ())]), "不在手里": spreads([v for r in X for v in r.get("free", ())])}, "手上的盘子": spreads([v for r in X for v in r.get("dish", ())]), "从拿起来以前的那一张搬的步": sum(r.get("early", 0) for r in X)}
    return d | (dict(zip(THING, (thing(X, v) for v in WHAT))) | {"显存最多": spreads([r["memory"] / 2 ** 20 for r in X]), "一局里找过几张": spreads([r["looked"] for r in X])} if w == PAIR else {})


PAIRS = ((PAIR, TRUTH), (IDEAL, TRUTH), (PAIR, IDEAL))


def report(rows, num=None):
    num, pick = num or rules(), picks()
    main = lambda c, w: [r for r in rows if (r["batch"], r["cell"], r["arm"]) == ("main", c, w)]
    at = {(r["cell"], r["arm"], r["episode"]): r for r in rows if r["batch"] == "main"}
    five = lambda a, b, key: contrast(paired(rows, a, b, key), pick)
    C = {"一": five(PAIR, TRUTH, "placed"), "二": five(PAIR, TRUTH, "right"), "四": five(PAIR, TRUTH, "bump")}
    name = {"placed": "放成", "right": "说对", "bump": "碰倒"}
    more = {f"{name[k]} {SAY[a]} − {SAY[b]}": five(a, b, k) for a, b in PAIRS for k in name if (a, b) != (PAIR, TRUTH)}
    more |= {f"{name[k]} {SAY[a]} − {SAY[b]} {SAY[c]}": contrast(paired(rows, a, b, k, (c,)), pick) for a, b in PAIRS for k in ("placed", "right") for c in CELLS}
    won = lambda a, b, key: {k: [[r["cell"], r["episode"]] for c in CELLS for r in main(c, a) if f(r[key], at[c, b, r["episode"]][key])] for k, f in (("救", lambda p, q: p and not q), ("丢", lambda p, q: q and not p))}
    new = [r for c in CELLS for r in main(c, PAIR)]
    said = [r for r in new if r["event"] == PLACED]
    G = {t: [r for r in rows if r["batch"] == f"gone_{w}"] for t, w in zip(THING, WHAT)}
    gone = {t: {"局": len(v), "报放好了": sum(r["event"] == PLACED for r in v), "停对": sum(r.get("stopped", False) for r in v), "没拿起来": sum(r["lift"] is None for r in v), "逐局": [[r["episode"], r["lift"], r["event"], r["steps"], r.get("clean"), r.get("both"), r.get("stopped", False)] for r in v]} for t, v in G.items()}
    none = {t: [[r["episode"], r["event"], r["steps"]] for r in rows if r["batch"] == f"none_{w}"] for t, w in zip(THING, WHAT)}
    third = third_of(new)
    R = {"五条": C, "别的差": more, "各支": {f"{SAY[c]} {SAY[w]}": arm(main(c, w), {r["episode"]: r for r in main(c, TRUTH)}, w) for c in CELLS for w in (TRUTH, IDEAL, PAIR)},
         "五格合起来": {SAY[w]: {"局": len(Y), "放成": sum(r["placed"] for r in Y), "报了": sum(r["event"] == PLACED for r in Y), "说对": sum(r["right"] for r in Y), "碰倒别的": sum(r["bump"] for r in Y)} for w in (TRUTH, IDEAL, PAIR) for Y in ([r for c in CELLS for r in main(c, w)],)},
         "看图五格": arm(new, {}, TRUTH) | dict(zip(THING, (thing(new, v) for v in WHAT))) | {"手上的碗": {"拿在手里": spreads([v for r in new for v in r.get("carry", ())]), "不在手里": spreads([v for r in new for v in r.get("free", ())])}, "从拿起来以前的那一张搬的步": sum(r.get("early", 0) for r in new), "显存最多": spreads([r["memory"] / 2 ** 20 for r in new])},
         "丢和救": {f"{name[k]} {SAY[a]} − {SAY[b]}": won(a, b, k) for a, b in PAIRS for k in ("placed", "right")}, "半路没了": gone, "一开始就没有": none,
         "报错的": [[r["cell"], r["arm"], r["episode"], r["at"], round(r["off"], 3), r["wrong"]] for c in CELLS for w in (TRUTH, IDEAL, PAIR) for r in main(c, w) if r["event"] == PLACED and not r["right"]]}
    R["判"] = verdict(C, (len(said), sum(r["right"] for r in said)), third, [(gone[t]["报放好了"], gone[t]["停对"]) for t in THING], num)
    return R


def predictions(R, one):
    """双方预测逐条判：连着写的都对才算。one：关一过了没有。→ [(谁, 第几条, 说的, 实际, 成立没有)]。"""
    C, V, S, G = R["五条"], R["判"], R["五格合起来"]["看图"], R["半路没了"]
    hold = lambda v, a, b: Fraction(str(a)) <= v <= Fraction(str(b))
    d, say = {k: C[k]["diff"] for k in C}, Fraction(100 * S["说对"], S["报了"]) if S["报了"] else Fraction(-1)
    big = {t: Fraction(100 * v["超过 10 毫米"], v["对上了"]) if v["对上了"] else Fraction(100) for t in THING for v in (R["看图五格"][t],)}
    plate, ideal = R["看图五格"]["盘子"]["超过 10 毫米"], R["别的差"]["说对 完美的眼睛 − 真值"]["diff"]
    f, ok = lambda v: f"{float(v):+.2f}", lambda b: "过" if b else "没过"
    first, two = f"{ok(V['一'])}，{f(d['一'])}", f"{ok(V['二'])}；报了的里说对 {float(say):.1f}%，说对 {S['说对']} 局，差 {f(d['二'])}"
    three, four, five = f"{ok(V['三'])}；碗 {float(big['碗']):.3f}%，盘子 {plate} 张、{float(big['盘子']):.3f}%", f"{ok(V['四'])}，{f(d['四'])}", f"{ok(V['五'])}；" + "，".join(f"{t}没了报“放好了” {G[t]['报放好了']} 局、停对 {G[t]['停对']}" for t in THING)
    clean, stop = V["五"] and all(G[t]["报放好了"] == 0 for t in THING), [G[t]["停对"] for t in THING]
    return [("Claude", 1, "关一六样都过", ok(one), bool(one)), ("Claude", 2, "第一条过，差在 −2.5～+0.5", first, V["一"] and hold(d["一"], -2.5, 0.5)), ("Claude", 3, "第二条过：报了的里说对 97%～100%；说对 465～495 局；差在 −3.5～+0.3", two, V["二"] and hold(say, 97, 100) and 465 <= S["说对"] <= 495 and hold(d["二"], -3.5, 0.3)),
            ("Claude", 4, "第三条过：碗超过 10 毫米的不到 0.05%，盘子 0 张", three, V["三"] and big["碗"] < Fraction("0.05") and plate == 0), ("Claude", 5, "第四条过，差在 −1～+1.2", four, V["四"] and hold(d["四"], -1, 1.2)), ("Claude", 6, "第五条过，报“放好了”0 局，停对的各 39～40", five, clean and all(39 <= v <= 40 for v in stop)), ("Claude", 7, "完美的眼睛 − 真值，说对，在 −1.5～+1.0", f(ideal), hold(ideal, -1.5, 1)),
            ("Astra", 1, "关一过", ok(one), bool(one)), ("Astra", 2, "第一条过，差在 −3.0～+0.5", first, V["一"] and hold(d["一"], -3, 0.5)), ("Astra", 3, "第二条过：报了的里说对 96%～100%；说对 455～490 局；差在 −3.0～+0.5", two, V["二"] and hold(say, 96, 100) and 455 <= S["说对"] <= 490 and hold(d["二"], -3, 0.5)),
            ("Astra", 4, "第三条过不了：碗超过 10 毫米的占 0.1%～1%，盘子不超过 0.1%", three, not V["三"] and hold(big["碗"], 0.1, 1) and big["盘子"] <= Fraction("0.1")), ("Astra", 5, "第四条过，差在 −1～+1.2", four, V["四"] and hold(d["四"], -1, 1.2)), ("Astra", 6, "第五条过，报“放好了”0 局，碗、盘子停对的各 38～40", five, clean and all(38 <= v <= 40 for v in stop)), ("Astra", 7, "完美的眼睛 − 真值，说对，在 −2～+0.5", f(ideal), hold(ideal, -2, 0.5))]


if __name__ == "__main__":
    r, X = rules(), registered()
    assert st.sha_of(design()) == SHA and Counter(x["batch"] for x in X) == {"main": 1500, "check": 100, "gone_bowl": 40, "gone_plate": 40, "none_bowl": 10, "none_plate": 10, "old": 30, "time": 10} and len({x["path"] for x in X}) == 1740 and sum(x["old"] is not None for x in X) == 30
    Z = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    assert np.isclose(twist(matrix([np.sin(0.1), 0, 0, np.cos(0.1)]) @ Z(0.5)), np.degrees(0.5), atol=1e-9) and longest([0, 1, 1, 0, 1, 1]) == (2, 1) and [stage_of(n, 10, 20) for n in (10, 11, 19, 20)] == [0, 1, 1, 2]
    print({k: v for k, v in vars(r).items() if k != "w"})
