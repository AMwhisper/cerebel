"""看图认盘子（V）· 核对和报表这边（设计见 docs/gen2/plate.md 第 6～8 节和登记）。只用 numpy 与标准库，不载入眼睛、相机和跑批那份数：清单、门槛都从设计原文和登记里读，主窗从旧记录另推。

    num = rules()                                   # 写死的数，从文档里读
    X = registered()                                # 清单：每一项是哪一批、哪一格、哪一档、几号，该在哪个文件
    w = window(old)                                 # 主窗：从换目标那一步起，到最后一次还会更新的那一步
    r = brief(rec, x, old, num)                     # 一局数成一行
    R = report(rows, num)                           # 全部的数；R["判"] 是三条判据和该走哪一步，只给结论，不打开任何东西
核对的几样（摆回去、送过什么、桌面、左右、高度、当场拍）都是一个函数，喂数组，返回问题，遇到不对的不提前返回。
"""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

DOC = Path(__file__).resolve().parents[3] / "docs/gen2/plate.md"
SHA, BYTES, TITLE = "8f055491d30a7c72c55f14d852330e9767bd30c4d24f7d2c9fba3fb863276e56", 16639, "# 看图认盘子（V）· 设计第 4 稿"
CELLS = ("here", "moved", "slide")
SAY = {"here": "原位", "moved": "开局就挪", "slide": "拿起才滑", "none": "没有盘子", "gone": "拿走又放回", "name": "名字档", "true": "圈好档"}
FOLDER = {"dev": "dev", "name": "main", "true": "main", "none": "none", "gone": "gone"}
WHY = ("新鲜", "没找到", "不在了", "点太少", "挡住了")
HAND = ("对", "没有数", "过期", "差太多")
LAYERS = ("盘子", "碗", "奶酪", "酒瓶", "柜子", "炉子", "酒架", "机器人", "桌子", "别的")
PLATE, BOWL = 3, 0                                                  # 在 state_obj_pos 里第几行
FIRST_Q = 10                                                        # 整份状态里四样东西的位姿从第几个数起，每样七个：位置、四元数
SPEEDS = 1 + 41 + 9                                                 # 速度从哪起是另推的：一共 79 个数 = 时间 1 + 位置 41 + 速度 37；机器人 9 个，四样东西各 6 个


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


class Rules:
    def __init__(self):
        d, t = design().decode(), text()
        self.least = pick(r"收过以后至少 (\d+) 个点", d, int)
        self.part = {"八": 0.8}[pick(r"不少于这一局见过的最大的(.)成", d, str)]
        self.wait = pick(r"离上一次找，都满 (\d+) 帧", d, int)
        self.keep, self.off = pick(r"它不超过 (\d+) 步、和这一步的真盘子水平差不超过 (\d+) 毫米，才算对", d, int)
        self.clear = pick(r"三档各自至少 (\d+) 局才过", d, int)
        self.fast_part, self.fast = pick(r"都算\），(\d+)% 的帧不超过 (\d+) 毫秒", d, int)
        self.none = pick(r"从头到尾一次都没报过的，至少 (\d+) 局", d, int)
        self.quiet_from, self.quiet_to, self.quiet = pick(r"拿走又放回的 40 局，第 (\d+)～(\d+) 帧一次都没报过的，至少 (\d+) 局", d, int)
        self.back_from, self.back_to, self.back_off, self.back = pick(r"第 (\d+)～(\d+) 帧里报了，而且头一次报的就差不超过 (\d+) 毫米的，至少 (\d+) 局", d, int)
        self.early = pick(r"第 0～(\d+) 帧看对过", d, int)
        self.steps = dict(zip(CELLS, (int(x.replace(",", "")) for x in pick(r"三档一共 ([\d,]+)、([\d,]+)、([\d,]+) 步", d, str))))
        self.single = tuple(sorted(pick(r"(\d+)、(\d+) 两局只有一步", d, int)))
        self.hop, self.out, self.back_at = 5.0, 5, 25
        assert "none 整局、gone 的第 5～24 帧：盘子的自由关节 z 减 5 米再刷新" in t and "gone 第 25 帧起到最后" in t
        self.near, self.dead = pick(r"门 (0\.\d+)、动了 (0\.\d+)", t)
        self.wrong, self.same = pick(r"认错 ≥ (\d+) 的先去掉", t, int), pick(r"真框交并比 < (0\.\d)，算认错", t)
        self.table, self.side = pick(r"算出来的差 < (0\.\d) 毫米", t), pick(r"绝对值 < (0\.\d) 毫米", t)
        self.low, self.high = pick(r"离盘子刚体原点的高度都要在 (−\d+)～\+(\d+) 毫米之间", t, lambda x: float(x.replace("−", "-")))
        self.pixels = [tuple(map(int, x)) for x in re.findall(r"\((\d+), (\d+)\)", re.search(r"桌面 8 个像素（行, 列）：(.*?)，用开发", t)[1])]
        self.names = re.search(r"名字，照这个次序：(.*?)，要找的是 (\w+)。", t)
        self.names, self.target = self.names[1].split("、"), self.names[2]
        self.weights = re.findall(r"：([\w.\-]+/[\w.\-]+)，版本 ([0-9a-f]{40})", t)
        assert len(self.pixels) == 8 and len(self.names) == 7 and len(self.weights) == 3 and self.fast_part == 95


_RULES = None


def rules():
    global _RULES
    _RULES = _RULES or Rules()
    return _RULES


def spread(said, step=1):
    """“000～009、050～059” → 编号。"""
    return [e for a, b in re.findall(r"(\d+)～(\d+)", said) for e in range(int(a), int(b) + 1, step)]


def source(cell, e):
    return f"runs/gen2_again/main/steps/carry00_again_i09_ep{e:03d}.npz" if cell == "slide" else f"runs/gen2_walk/walk/steps/{'goal' if cell == 'moved' else 'here'}_walk_i09_ep{e:03d}.npz"


def registered():
    """正式和开发的清单，从登记 a 的原文推 → [{part, cell, tier, finder, episode, path, source}]。finder：开发的照档名，正式的 None = 照定下的那一个。"""
    t = text()
    dev = spread(re.search(r"dev：here、moved、slide 各 (.*?)，gdino、owl、true 三份，180", t)[1])
    top, low, lost = re.search(r"编号 0～(\d+) 里 编号 mod 50 ≥ (\d+) 的 120 个；moved 去掉 (\d+)。359 局，name、true 各一份，718", t).groups()
    main = [e for e in range(int(top) + 1) if e % 50 >= int(low)]
    none, gone = (spread(x) for x in re.search(r"none：(.*?)，gone：(.*?)，只有 name，各 40", t).groups())
    out = [("dev", c, w, e) for c in CELLS for w in ("gdino", "owl", "true") for e in dev] + [("dev", "none", w, e) for w in ("gdino", "owl") for e in dev]
    out += [(w, c, w, e) for w in ("name", "true") for c in CELLS for e in main if (c, e) != ("moved", int(lost))] + [("none", "none", "name", e) for e in none] + [("gone", "gone", "name", e) for e in gone]
    return [{"part": p, "cell": c, "tier": w, "episode": e, "path": f"{FOLDER[p]}/steps/{c}_{w}_ep{e:03d}.npz", "source": source(c, e)} for p, c, w, e in out]


# ======================================================================
# 旧记录：P 拿着走的规矩，主窗
# ======================================================================
def follow(o, over, c, see, near, dead):
    """照 P 拿着走的规矩（again.Follow 的 follow），从第 c 步起每步走完以后 → (认的在哪 [步, 2], 门开没开)。
    o：四样东西的位置，第 n 行是走完第 n 步的；over[n − 1]：走完第 n 步时张过爪没有；see(n) → 那时手上的目的地（三维），None = 没有能用的数。
    没有能用的数那一步不重新认，门照上一次认的位置算；一次都没认过，门只会因为张爪关，等到头一次有数才认。都不能用真值补。"""
    last, door, seen, doors = None, True, [], []
    for n in range(c, len(o)):
        g, held, let = see(n), o[n, BOWL], bool(over[n - 1])
        if last is None:
            if g is not None and (n == c or door and not let):
                last = np.array(g, float)
                door = not (let or np.linalg.norm(held - last) < near)
            elif let:
                door = False
        else:
            if door and (let or np.linalg.norm(held - (last if g is None else g)) < near):
                door = False
            if door and g is not None and np.hypot(g[0] - last[0], g[1] - last[1]) > dead:
                last = np.array(g, float)
        seen.append(np.full(2, np.nan) if last is None else last[:2].copy())
        doors.append(door)
    return np.array(seen), np.array(doors, bool)


def truth_of(old, lag=0):
    return lambda n: old["state_obj_pos"][max(n - lag, 0), PLATE]


def window(old, num=None):
    """主窗的头尾，两头都算：(c, c + max(0, 开着的步数 − 1))。关门那一步不算。没有换目标 → None。"""
    num, c = num or rules(), old["meta"]["walk"]["changed"]
    if c is None:
        return None
    _, door = follow(old["state_obj_pos"], old["walk_over"].astype(bool), c, truth_of(old), num.near, num.dead)
    return c, c + max(0, int(door.sum()) - 1)


def p_rule(old, num=None):
    """设计第 8 节第 6 条：喂当年的真值，认的位置、门开没开，和 P 自己记的逐位相同 → 问题，核了几步。"""
    num, c = num or rules(), old["meta"]["walk"]["changed"]
    seen, door = follow(old["state_obj_pos"], old["walk_over"].astype(bool), c, truth_of(old), num.near, num.dead)
    return [w for w, a, b in (("认的位置", seen, old["again_seen"][c - 1:]), ("门", door, old["again_open"][c - 1:])) if not np.array_equal(a, b)], len(door)


# ======================================================================
# 一局：核对
# ======================================================================
def expected(old, cell, back, num):
    """这一局每一帧该摆成的整份状态，另推。back：开局就挪那一档同编号第 0 帧里盘子的七个数。"""
    f, q = np.array(old["flat"]), FIRST_Q + 7 * PLATE
    v = SPEEDS + 6 * PLATE
    n = np.arange(len(f))
    away = np.full(len(f), cell == "none") | (cell == "gone") & (n >= num.out) & (n < num.back_at)
    f[away, q + 2] -= num.hop
    if cell == "gone":
        f[num.back_at:, q:q + 7], f[num.back_at:, v:v + 6] = back, 0.0
    return f, away


def put_back(rec, old, cell, back, num):
    """第 1 条：设施、整份状态和旧记录逐位相同（动过盘子的那几帧照单子另推）；刷新以后四样东西的世界位置等于自己那几个关节值；真盘子就是其中那一样 → 问题。"""
    want, _ = expected(old, cell, back, num)
    bad = [w for w, a, b in (("整份状态", rec["flat"], want), ("设施的位置", rec["fixture_pos"], old["fixture_pos"]), ("设施的朝向", rec["fixture_quat"], old["fixture_quat"])) if not np.array_equal(a, b)]
    joints = np.stack([rec["flat"][:, FIRST_Q + 7 * i:FIRST_Q + 7 * i + 3] for i in range(4)], 1)
    bad += [] if np.array_equal(rec["things"], joints) else ["东西的世界位置和关节值不同"]
    bad += [] if np.array_equal(rec["plate"], rec["things"][:, PLATE]) else ["真盘子不是那一样"]
    return bad + ([] if len(rec["n"]) == len(old["flat"]) and np.array_equal(rec["n"], np.arange(len(old["flat"]))) else ["帧数、帧号"])


def told_right(rec, x):
    """第 5 条：送过去的只有图、深度、标定、名字；真轮廓只有圈好档第 0 帧送过一次；眼睛的进程里没有不该有的 → 问题。"""
    m, T, ring = rec["meta"], len(rec["n"]), x["tier"] == "true"
    want = {"begin fovy mat names pos size target": 1, "see depth rgb": T - ring, "rest": 1} | ({"see depth outline rgb": 1} if ring else {})
    bad = [] if m["sent"] == want else [f"送过的不对：{sorted(m['sent'])}"]
    bad += [] if m["eye"]["barred"] == [] and m["last"]["barred"] == [] else ["眼睛的进程里有不该有的模块"]
    return bad + ([] if m["eye"]["find"] == (m["finder"] or "none") else ["眼睛不是这一档的"])


def sourced(rec, x, plan, num):
    """这个文件该是哪一局：编号、旧记录、提交、认名字的模型、权重的版本 → 问题。"""
    m = rec["meta"]
    want = {"part": x["part"], "cell": x["cell"], "tier": x["tier"], "episode": x["episode"], "source": x["source"], "file": x["path"].split("/", 1)[1], "git_commit": plan["commit"], "git_dirty": False, "weights": plan["weights"], "names": num.names, "target": num.target,
            "finder": None if x["tier"] == "true" else x["tier"] if x["part"] == "dev" else plan["finder"], "plate": source("moved", x["episode"]) if x["cell"] == "gone" else None}
    return [f"{k} 不对" for k, v in want.items() if m.get(k, "没有") != v]


def twins(a, b):
    """名字档、圈好档是同一批图：每帧深度的摘要，真轮廓、真盘子都逐位相同 → 问题。彩色照修订那一条另核，见 apart、proof。"""
    return [w for k, w in (("depth_sha", "深度"), ("truth", "真轮廓"), ("plate", "真盘子")) if not np.array_equal(a[k], b[k])] + ([] if len(a["rgb_sha"]) == len(b["rgb_sha"]) else ["帧数"])


def let_through():
    """修订里放行的那几帧，从文档读 → [(格, 编号, 第几帧)]。"""
    after = text().split("# 修订：“同一批图”那一条", 1)[1]
    return sorted((c, int(e), int(n)) for c, e, ns in re.findall(r"^   - (here|moved|slide) (\d{3})：第 ([\d、]+) 帧$", after, re.M) for n in ns.split("、"))


def apart(a, b):
    """两份里彩色摘要不同的是哪几帧。"""
    return np.flatnonzero(a["rgb_sha"] != b["rgb_sha"]).tolist()


def proof(two, shas, outline):
    """修订第 3 条：两张重画的图自己作证。摘要现算，一张等于名字档存的、一张等于圈好档存的；再直接比 → (问题, 最多差几级, 几个像素不同, 其中几个在真轮廓里)。"""
    two = np.asarray(two)
    if two.dtype != np.uint8 or two.ndim != 4 or two.shape[0] != 2 or two.shape[1:3] != outline.shape or two.shape[3] != 3:
        return ["不是两张图"], None, None, None
    said = [sha_of(f"{p.dtype.str}{p.shape}".encode() + np.ascontiguousarray(p).tobytes())[:16] for p in two]
    gap = np.abs(two[0].astype(int) - two[1])
    where = gap.any(-1)
    bad = [] if sorted(said) == sorted(map(str, shas)) and len(set(said)) == 2 else ["两张图的摘要对不上两档存的"]
    return bad + ([] if gap.max() <= 1 else [f"差 {gap.max()} 级"]), int(gap.max()), int(where.sum()), int((where & outline).sum())


EYE = ("n", "pos", "of", "fresh", "why", "score", "count", "area", "big", "big_of", "spot", "looked", "found", "box", "box_score", "ring", "inside_n")      # 眼睛报的，不含耗时


def no_peek(rec, main):
    """第 4 条：从 cut 起换成乱码重跑，前面的和正式那一局一个数不变；换了的那些帧确实是乱码 → 问题，核了几帧。"""
    k = rec["meta"]["cut"]
    bad = [w for w in EYE if not np.array_equal(rec[w][:k], main[w][:k], equal_nan=rec[w].dtype.kind == "f")]
    n = int(main["inside_n"][:k].sum())
    bad += [] if np.array_equal(rec["inside"][:n], main["inside"][:n]) else ["inside"]
    bad += [] if np.array_equal(rec["rgb_sha"][:k], main["rgb_sha"][:k]) and np.array_equal(rec["depth_sha"][:k], main["depth_sha"][:k]) else ["前面的图不同"]
    return bad + ([] if 0 < k < len(rec["n"]) and not (rec["rgb_sha"][k:] == main["rgb_sha"][k:]).any() and not (rec["depth_sha"][k:] == main["depth_sha"][k:]).any() else ["没有换成乱码"]), k


# ======================================================================
# 换算对不对：这几样另写一遍射线，不用 perception.place 的
# ======================================================================
def straight(cam, row, col):
    """像素中心那条射线，沿前方长 1，世界系。cam = (位置, 朝向, 竖直视角, 边长)。"""
    pos, mat, fovy, size = cam
    h = np.tan(np.radians(fovy) / 2)
    right, up = (2 * (col + 0.5) / size - 1) * h, (1 - 2 * (row + 0.5) / size) * h
    return right * mat[:, 0] + up * mat[:, 1] - mat[:, 2]


def table_off(depth, who, cam, height, num, way=straight):
    """第 3 条甲：桌面那 8 个像素最前面的是桌子；深度和射线交桌面算出来的，差几毫米 → (问题, 差)。way：射线用哪一份算，另写的或者眼睛用的。"""
    off, bad = [], []
    for r, c in num.pixels:
        ray = way(cam, r, c)
        off.append(1000 * (float(depth[r, c]) - (height - cam[0][2]) / ray[2]))
        bad += [] if LAYERS[who[r, c]] == "桌子" else [f"({r}, {c}) 最前面的是{LAYERS[who[r, c]]}"]
    return bad + ([f"桌面差 {max(map(abs, off)):.3f} 毫米"] if not max(map(abs, off)) < num.table else []), off


def side_off(spot, plate, cam):
    """第 3 条乙：真轮廓走同一套换算以后减真盘子，投到相机右轴上，毫米，带正负号。40 份取平均以后再判。"""
    return 1000 * float((np.asarray(spot) - plate) @ cam[1][:, 0])


def heights(depth, outline, plate, cam, num):
    """第 3 条丙：真轮廓里（没收过的）每个像素离盘子刚体原点多高，毫米 → (最低, 最高, 出界几个像素)。"""
    row, col = np.nonzero(outline)
    pos, mat, fovy, size = cam
    h, d = np.tan(np.radians(fovy) / 2), depth[row, col].astype(float)
    z = pos[2] + d * ((2 * (col + 0.5) / size - 1) * h * mat[2, 0] + (1 - 2 * (row + 0.5) / size) * h * mat[2, 1] - mat[2, 2])
    up = 1000 * (z - plate[2])
    return (float(up.min()), float(up.max()), int(((up < num.low) | (up > num.high)).sum())) if len(up) else (np.nan, np.nan, 0)


def same_shot(stop, old, n, now, before, after):
    """第 2 条：真跑到第 n 步停住当场拍的，和重画的第 n 张比；和第 n − 1、n + 1 张比必须不同。各张是 (彩色, 深度, 真轮廓) → 问题。"""
    bad = [] if np.array_equal(stop["flat"], old["flat"][n]) else ["停住那一步的状态和旧记录不同"]
    bad += [] if np.array_equal(stop["after"], stop["flat"]) else ["刷新动了状态"]
    bad += [] if np.array_equal(stop["depth"], now[1]) else ["深度"]
    bad += [] if np.array_equal(stop["truth"], now[2]) else ["轮廓"]
    bad += [] if np.abs(stop["rgb"].astype(int) - now[0]).max() <= 1 else ["彩色差过 1"]
    return bad + [f"和第 {w} 步的分不开" for w, s in ((n - 1, before), (n + 1, after)) if np.array_equal(stop["depth"], s[1])]


# ======================================================================
# 一局：数成一行
# ======================================================================
def rings(rec, name, rows):
    """打包的圈 → 指定几帧的图。"""
    size = int(round(np.sqrt(8 * rec[name].shape[1])))
    return np.unpackbits(rec[name][rows], axis=1).reshape(-1, size, size).astype(bool)


def one_in(mask):
    """收 1 像素：九个格子都有才留；画面外当没有。"""
    m = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), np.uint8)
    m[1:-1, 1:-1] = mask
    s = np.zeros_like(mask, np.uint8)
    for i in range(3):
        for j in range(3):
            s += m[i:i + mask.shape[0], j:j + mask.shape[1]]
    return s == 9


def flat_spot(ring, cam, height):
    """不用深度：收过的圈里行、列的平均，射到桌面 → 水平位置。"""
    row, col = np.nonzero(one_in(ring))
    ray = straight(cam, row.mean(), col.mean())
    return (cam[0] + ray * (height - cam[0][2]) / ray[2])[:2]


def both(a, b):
    """两个圈的交并比。"""
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def backlog(sec, gap):
    """每 gap 秒来一张，一张报完才看下一张 → 每一帧报完那一刻，已经送到、还没报的张数，取最大。"""
    came, t, most = gap * np.arange(len(sec)), 0.0, 0
    for n, s in enumerate(sec):
        t = max(t, came[n]) + s
        most = max(most, int(np.searchsorted(came, t, side="right")) - n - 1)
    return most


def brief(rec, x, old, num=None):
    """一局 → 一行：判据要的，和只描述的。距离都是毫米，水平的。"""
    num, T, cell = num or rules(), len(rec["n"]), x["cell"]
    n, of, pos, fresh, plate = np.arange(T), rec["of"], rec["pos"], rec["fresh"], rec["plate"]
    gap = np.hypot(pos[:, 0] - plate[:, 0], pos[:, 1] - plate[:, 1])      # 手上的数和这一步的真盘子，米；新鲜的那几帧就是同一帧的差。过没过线直接拿米比
    far = 1000 * gap
    tracked = np.isfinite(rec["score"]) & ~rec["looked"] & (n > 0)
    r = {"part": x["part"], "cell": cell, "tier": x["tier"], "episode": x["episode"], "T": T, "fresh": int(fresh.sum()), "why": np.bincount(rec["why"], minlength=len(WHY)).tolist(), "finds": int(rec["looked"][1:].sum()), "found": int(rec["found"][1:].sum()),
         "sec": rec["sec"], "tracked": tracked, "looked": rec["looked"], "backlog": backlog(rec["sec"], num.fast / 1000), "ring_on": rec["ring_on"][fresh].sum(0).tolist()}
    if x["tier"] != "true":                                         # 第一帧认得怎样
        on = rec["box_on"][0]
        r["first"] = {"found": bool(rec["found"][0]), "same": float(on[0]) if rec["found"][0] else 0.0, "on": LAYERS[int(np.argmax(on))] if rec["found"][0] and on.max() > 0 else "没有框" if not rec["found"][0] else "什么都不是", "score": float(rec["box_score"][0])}
        r["first"]["right"] = r["first"]["same"] >= num.same
    lapse = Counter()                                               # 没量到的那些帧，历史最大是不是来自盘子
    src = {k: both(*(rings(rec, w, [k])[0] for w in ("ring", "truth"))) for k in sorted(set(rec["big_of"][~fresh].tolist()) - {-1})}
    for k in rec["big_of"][~fresh].tolist():
        lapse["没建立" if k < 0 else "对得上" if src[k] >= num.same else "对不上"] += 1
    r["lapse"] = dict(lapse)
    if cell in CELLS:
        c, last = window(old, num)
        w = np.arange(c, last + 1)
        kind = np.where(of[w] < 0, 1, np.where(w - of[w] > num.keep, 2, np.where(gap[w] <= num.off / 1000, 0, 3)))
        cam = rec["cam_pos"], rec["cam_mat"], float(rec["cam_fovy"]), int(round(np.sqrt(8 * rec["ring"].shape[1])))
        r |= {"c": c, "last": last, "kind": kind, "clear": bool((kind == 0).all()), "near": int(((kind == 0) & (gap[w] <= 0.005)).sum())}
        parts = {"主窗": fresh & (n >= c) & (n <= last), "以前": fresh & (n < c), "以后": fresh & (n > last)}
        r["off"] = {k: far[v] for k, v in parts.items()}
        r["many"] = {"主窗": last - c + 1, "以前": c, "以后": T - 1 - last}
        r["high"] = 1000 * (pos[parts["主窗"], 2] - plate[parts["主窗"], 2])
        k = np.flatnonzero(parts["主窗"])
        r["flat"] = np.array([1000 * np.hypot(*(flat_spot(m, cam, rec["meta"]["table"]) - plate[i, :2])) for i, m in zip(k, rings(rec, "ring", k))])
        r["late"] = lags(rec, old, c, num)
    if cell == "none":
        r["clean"] = not fresh.any()
    if cell == "gone":
        good = fresh & (gap <= num.back_off / 1000)
        back = np.flatnonzero(fresh & (n >= num.back_from) & (n <= num.back_to))
        r |= {"quiet": not fresh[num.quiet_from:num.quiet_to + 1].any(), "back": bool(len(back) and good[back[0]]), "back_at": int(back[0]) if len(back) else None, "back_far": float(far[back[0]]) if len(back) else None, "early": bool(good[:num.early + 1].any()), "grace": int(fresh[num.out:num.quiet_from].sum())}
        r["all three"] = r["early"] and r["quiet"] and r["back"]
    return r


def lags(rec, old, c, num):
    """拿量到的数、拿真值，各晚 0～4 步照 P 的规矩重放：最后认的位置，和真值、不晚那一份的差（毫米）。一直没认到 → None。"""
    o, over = old["state_obj_pos"], old["walk_over"].astype(bool)
    end = follow(o, over, c, truth_of(old), num.near, num.dead)[0][-1]

    def eye(lag):
        def see(n):
            m = max(n - lag, 0)
            return rec["pos"][m] if rec["of"][m] >= 0 and m - rec["of"][m] <= num.keep else None
        return see
    out = {}
    for who, make in (("眼睛", eye), ("真值", lambda lag: truth_of(old, lag))):
        ends = [follow(o, over, c, make(lag), num.near, num.dead)[0][-1] for lag in range(5)]
        out[who] = [None if np.isnan(p[0]) else 1000 * float(np.hypot(*(p - end))) for p in ends]
    return out


# ======================================================================
# 判据、怎么走、开发选哪一个
# ======================================================================
MANY = {"here": 120, "moved": 119, "slide": 120, "none": 40, "gone": 40}
GO = {"都过": "三条都过：写第二份设计，真的带着手走（设计第 10 节），另行批准",
      "一圈好过": "一没过，圈好档照同样的判法却过：卡在第一眼或者重找这条链上。停下，看是认错了还是框起步圈坏了",
      "一圈好没过": "一没过，圈好档也没过：看是跟丢、挡住还是换算错，停下",
      "二": "只有二没过：停下，谈隔一帧看一次（要重新跑，不能从这次抽）",
      "三": "只有三没过：有效标不能信，修好以前不接控制",
      "二三": "一过，二、三都没过：停下，两样都报"}


def verdict(clear, ring, fast, none, quiet, back, num=None, many=None):
    """三条判据和该走哪一步。clear、ring：{格: 看准几局}，名字档、圈好档；fast = (不超过线的帧数, 常规跟踪的帧数)；none、quiet、back：几局。只给结论，不打开任何东西。局数不对在外面核。"""
    num = num or rules()
    one, two = all(clear[c] >= num.clear for c in CELLS), fast[1] > 0 and fast[0] * 20 >= fast[1] * 19
    three = none >= num.none and quiet >= num.quiet and back >= num.back
    also = all(ring[c] >= num.clear for c in CELLS)
    go = ("一圈好过" if also else "一圈好没过") if not one else "都过" if two and three else "二" if three else "三" if two else "二三"
    return {"一": one, "二": two, "三": three, "圈好档照一": also, "走": go, "说": GO[go]}


def choose(wrong, false, num=None):
    """登记 h：{认名字的: 认错几份}、{…: 误报几局} → 用哪一个；两个都认错太多 → None（停）。"""
    num = num or rules()
    left = [f for f in ("gdino", "owl") if wrong[f] < num.wrong]
    return min(left, key=lambda f: (wrong[f] + false[f], false[f], f != "gdino"), default=None)


def dev_counts(rows, num=None):
    """开发的几局 → (认错, 误报)，各 {认名字的: 几个}。正的只数 here、moved 的第一帧，slide 和 here 的是同一张。"""
    w = {f: sum(not r["first"]["right"] for r in rows if r["part"] == "dev" and r["tier"] == f and r["cell"] in ("here", "moved")) for f in ("gdino", "owl")}
    return w, {f: sum(r["fresh"] > 0 for r in rows if r["part"] == "dev" and r["tier"] == f and r["cell"] == "none") for f in ("gdino", "owl")}


# ======================================================================
# 报表
# ======================================================================
def spreads(v):
    """中位、95%、最大；没有就是空。"""
    v = np.asarray(v, float)
    return {"个": int(len(v))} | ({"中位": float(np.median(v)), "95%": float(np.percentile(v, 95)), "最大": float(v.max())} if len(v) else {})


def join(rows, f):
    v = [np.asarray(f(r), float) for r in rows]
    return np.concatenate(v) if v else np.zeros(0)


def report(rows, num=None):
    """正式的几批 → 全部的数。"""
    num, R = num or rules(), {}
    at = lambda part, cell: [r for r in rows if r["part"] == part and r["cell"] == cell]
    three = {}
    for tier in ("name", "true"):
        for c in CELLS:
            X = at(tier, c)
            kinds = np.concatenate([r["kind"] for r in X]) if X else np.zeros(0, int)
            three[tier, c] = {"局": len(X), "看准": sum(r["clear"] for r in X), "步": int(len(kinds)), "步 几种": {h: int((kinds == k).sum()) for k, h in enumerate(HAND)}, "局 几种": {h: sum(bool((r["kind"] == k).any()) for r in X) for k, h in enumerate(HAND) if k},
                              "没看准": [r["episode"] for r in X if not r["clear"]], "5 毫米以内的步": sum(r["near"] for r in X),
                              **{f"新鲜 {w}": spreads(join(X, lambda r: r["off"][w])) | {"帧": sum(r["many"][w] for r in X), "5 毫米以内": int((join(X, lambda r: r["off"][w]) <= 5).sum())} for w in ("主窗", "以前", "以后")},
                              "高度差": {"个": int(len(h := join(X, lambda r: r["high"])))} | ({"中位": float(np.median(h)), "最低": float(h.min()), "最高": float(h.max())} if len(h) else {}), "不用深度": spreads(join(X, lambda r: r["flat"])),
                              "晚": {who: [{**spreads(v := [r["late"][who][k] for r in X if r["late"][who][k] is not None]), "10 毫米以内": sum(a <= 10 for a in v), "没认到": sum(r["late"][who][k] is None for r in X)} for k in range(5)] for who in ("眼睛", "真值")}}
    R["三格"] = {f"{SAY[t]} {SAY[c]}": v for (t, c), v in three.items()}
    named = [r for c in CELLS for r in at("name", c)]
    once = [r for r in named if r["cell"] != "slide"]               # 原位和拿起才滑的第一帧是同一张
    R["第一帧"] = {"认对 局": sum(r["first"]["right"] for r in named), "局": len(named), "认对 份": sum(r["first"]["right"] for r in once), "份": len(once), "认错成了": dict(sorted(Counter(r["first"]["on"] for r in named if not r["first"]["right"]).items())), "认错的": [[r["cell"], r["episode"]] for r in named if not r["first"]["right"]],
                  "交并比": {"最小": min((r["first"]["same"] for r in named), default=None), "中位": float(np.median([r["first"]["same"] for r in named])) if named else None}}
    R["重找"] = {SAY[c]: {"找": sum(r["finds"] for r in at(p, c)), "找到": sum(r["found"] for r in at(p, c)), "有重找的局": sum(r["finds"] > 0 for r in at(p, c))} for p, c in (*(("name", c) for c in CELLS), ("none", "none"), ("gone", "gone"))}
    sec, tr = join(named, lambda r: r["sec"]), np.concatenate([r["tracked"] for r in named]) if named else np.zeros(0, bool)
    first = np.array([r["sec"][0] for r in named])
    again = join(named, lambda r: r["sec"][1:][r["looked"][1:]])
    ms = 1000 * sec
    R["耗时"] = {"常规跟踪": spreads(ms[tr]), "不超过线的": int((ms[tr] <= num.fast).sum()), "全部": spreads(ms) | ({"平均": float(ms.mean())} if len(ms) else {}), "第一帧": spreads(1000 * first), "重找": spreads(1000 * again), "最多积压": max((r["backlog"] for r in named), default=0), "积压过的局": sum(r["backlog"] > 0 for r in named)}
    N, G = at("none", "none"), at("gone", "gone")
    R["没有盘子"] = {"局": len(N), "干净": sum(r["clean"] for r in N), "误报": [[r["episode"], r["fresh"]] for r in N if not r["clean"]]}
    R["拿走又放回"] = {"局": len(G), "拿走时干净": sum(r["quiet"] for r in G), "放回后头一次就对": sum(r["back"] for r in G), "三样都做到": sum(r["all three"] for r in G), "第 0～4 帧看对过": sum(r["early"] for r in G),
                    "逐局": [[r["episode"], r["early"], r["grace"], r["quiet"], r["back_at"], None if r["back_far"] is None else round(r["back_far"], 3), r["back"]] for r in G]}
    R["没量到的帧"] = {f"{SAY[t]} {SAY[c]}": {k: sum(r["lapse"].get(k, 0) for r in at(p, c)) for k in ("没建立", "对得上", "对不上")} | {w: sum(r["why"][i] for r in at(p, c)) for i, w in enumerate(WHY)} for p, t, c in (*((t, t, c) for t in ("name", "true") for c in CELLS), ("none", "name", "none"), ("gone", "name", "gone"))}
    R["圈落在"] = {f"{SAY[t]} {SAY[c]}": dict(zip(LAYERS, np.sum([r["ring_on"] for r in at(p, c)], 0).tolist())) for p, t, c in (*((t, t, c) for t in ("name", "true") for c in CELLS), ("none", "name", "none"), ("gone", "name", "gone")) if at(p, c)}
    late = {tier: [sum(len(r["off"]["以后"]) for c in CELLS for r in at(tier, c)), sum(r["many"]["以后"] for c in CELLS for r in at(tier, c))] for tier in ("name", "true")}
    R["关门以后新鲜"] = {SAY[t]: v for t, v in late.items()}
    R["判"] = verdict({c: three["name", c]["看准"] for c in CELLS}, {c: three["true", c]["看准"] for c in CELLS}, (R["耗时"]["不超过线的"], R["耗时"]["常规跟踪"]["个"]), R["没有盘子"]["干净"], R["拿走又放回"]["拿走时干净"], R["拿走又放回"]["放回后头一次就对"], num)
    return R


def predictions(R):
    """双方预测逐条判：连着写的都对才算。→ [(谁, 第几条, 说的, 实际, 成立没有)]。"""
    three = {c: R["三格"][f"名字档 {SAY[c]}"] for c in CELLS}
    k, mid = {c: v["看准"] for c, v in three.items()}, {c: v["新鲜 主窗"].get("中位", np.nan) for c, v in three.items()}
    right, late, V = R["第一帧"]["认对 局"], R["关门以后新鲜"]["名字档"], R["判"]
    part = late[0] / late[1] if late[1] else np.nan
    clean, back = R["没有盘子"]["干净"], R["拿走又放回"]["放回后头一次就对"]
    inside = lambda a: all(lo <= k[c] <= hi for c, (lo, hi) in zip(CELLS, a))
    seen, mids = "、".join(str(k[c]) for c in CELLS), "、".join(f"{mid[c]:.2f}" for c in CELLS)
    return [("Claude", 1, "三档都过第一条：原位 116～120，开局就挪 115～119，拿起才滑 114～120", seen, V["一"] and inside(((116, 120), (115, 119), (114, 120)))),
            ("Claude", 2, "359 局里第一帧认对至少 354", f"{right}", right >= 354), ("Claude", 3, "主判的那几步里新鲜的差，三档的中位都不到 3 毫米", mids, all(v < 3 for v in mid.values())),
            ("Claude", 4, "拿起才滑的中位不比开局就挪的多 1 毫米以上", f"多 {mid['slide'] - mid['moved']:+.2f}", mid["slide"] - mid["moved"] < 1), ("Claude", 5, "第二条过", "过" if V["二"] else "没过", V["二"]),
            ("Claude", 6, "没有盘子的 40 局里至少 1 局误报，但仍有 38 局以上干净", f"干净 {clean}", 38 <= clean <= 39), ("Claude", 7, "关门以后，新鲜有效的不到四成", f"{100 * part:.1f}%", part < 0.4),
            ("Astra", 1, "第一条不过；原位 110～119，开局就挪 108～119，拿起才滑 102～116", f"{'过' if V['一'] else '没过'}；{seen}", not V["一"] and inside(((110, 119), (108, 119), (102, 116)))),
            ("Astra", 2, "359 局第一帧认对 335～357", f"{right}", 335 <= right <= 357), ("Astra", 3, "新鲜的水平差，三档的中位各在 1.5～4 毫米", mids, all(1.5 <= v <= 4 for v in mid.values())),
            ("Astra", 4, "拿起才滑的中位不比开局就挪的多 1.5 毫米以上", f"多 {mid['slide'] - mid['moved']:+.2f}", mid["slide"] - mid["moved"] < 1.5), ("Astra", 5, "95% 的常规跟踪帧不超过 50 毫秒", "过" if V["二"] else "没过", V["二"]),
            ("Astra", 6, "第三条不过；没有盘子的干净 32～40 局，放回以后找回来的 28～37 局", f"{'过' if V['三'] else '没过'}；{clean}、{back}", not V["三"] and 32 <= clean <= 40 and 28 <= back <= 37), ("Astra", 7, "关门以后，新鲜有效的占 15%～55%", f"{100 * part:.1f}%", 0.15 <= part <= 0.55)]


def leaves(R, at=""):
    """报表摊平成 {路径: 数}，和另写的那份一个一个比。"""
    if isinstance(R, dict):
        return {k: v for a, b in R.items() for k, v in leaves(b, f"{at}/{a}").items()}
    if isinstance(R, (list, tuple)):
        return {k: v for a, b in enumerate(R) for k, v in leaves(b, f"{at}/{a}").items()} | {f"{at}/几个": len(R)}
    return {at: R}


def load(path):
    with np.load(path) as z:
        return {k: json.loads(str(z[k])) if k == "meta" else z[k] for k in z.files}


def sha_of(b):
    return hashlib.sha256(b).hexdigest()


if __name__ == "__main__":
    r = rules()
    assert sha_of(design()) == SHA and len(registered()) == 1018 and Counter(x["part"] for x in registered()) == {"dev": 220, "name": 359, "true": 359, "none": 40, "gone": 40}
    print({k: v for k, v in vars(r).items()})
