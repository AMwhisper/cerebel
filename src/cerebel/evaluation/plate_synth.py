"""看图认盘子（V）的合成检查：不载入看图模型，也不开仿真。三样：
  手算例    什么时候找、历史最大、过期、第一帧就没有、拿走又放回、主窗、三条判据每一行、选模型、积压、框
  故意弄错  设计第 8 节第 8 条的每一种，另加几种：改源码（一次只改一处）、改画面、改存下的记录；记下是哪一条抓住的，跑到报错的不算抓住
  假批次    照登记的清单从头走一遍：假画面（numpy 射线，东西的位置取自真的旧记录）、假眼睛（只看图），核对、复算、报表全过；再弄坏几样，都要停下
假眼睛走的是真的 place.Eye 和真的管道格式，只有认名字的、跟踪的是假的：盘子、碗在假画面里各有一种颜色，它照颜色圈。
"""
import contextlib
import importlib.util
import io
import json
import re
import shutil
import tempfile
import time
import types
from collections import Counter
from functools import partial
from multiprocessing import Pool, get_context
from pathlib import Path
from types import SimpleNamespace as Sp

import numpy as np

from cerebel.evaluation import plate as pl
from cerebel.evaluation import plate_design as pd
from cerebel.evaluation import plate_stats as pt
from cerebel.perception import place

POSE = np.array([0.6586131746834771, 0.0, 1.6103500240372423]), np.array([[0.0, -0.6277, 0.7785], [1.0, 0.0, 0.0], [0.0, 0.7785, 0.6277]]), 45.0      # 差不多就是 agentview
POSE[1][:] = np.linalg.qr(POSE[1])[0] * np.sign(np.diag(np.linalg.qr(POSE[1])[1]))
COLOR = np.array([200, 120, 60, 80, 40, 160, 90, 30, 220, 10], np.uint8)      # 每一样在彩色第一层的颜色，次序照 LAYERS
TABLE = 0.9
OTHER = Path(__file__).resolve().parents[3] / "scripts/gen2_plate_recount.py"


def script(path=OTHER):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def twisted(mod, a, b, name=None):
    """把一个模块的源码改一处，另外载入一份；要改的那句必须正好出现一次。"""
    text = Path(mod.__file__).read_text()
    if text.count(a) != 1:
        raise ValueError(f"{mod.__name__} 里“{a}”出现了 {text.count(a)} 次")
    m = types.ModuleType(name or mod.__name__ + "_twisted")
    m.__file__ = mod.__file__
    exec(compile(text.replace(a, b), mod.__file__, "exec"), m.__dict__)
    return m


# ======================================================================
# 假场面
# ======================================================================
class World:
    """接口和 plate.Stage 一样。盘子、碗是两块水平的圆片，手是一个球；手下面有一根看不见的细杆，只有 sites 开着才会混进深度。
    wrong：flip 没翻正；raw 深度没换成米；site 深度画了标记点；late 图晚一步。"""

    def __init__(self, wrong=()):
        self.wrong, self.back = set(wrong), None
        self.lens = lens = place.Lens(*POSE, pd.SIZE)
        r, c = np.mgrid[:pd.SIZE, :pd.SIZE]
        self.ray, self.cam, self.scene = lens.rays(r, c), Sp(pose=lambda: tuple(np.array(v) if np.ndim(v) else v for v in POSE)), Sp(state_spec=Sp(objects=("akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1")))
        self.table_depth = (TABLE - POSE[0][2]) / self.ray[..., 2]
        self.table_depth[self.table_depth <= 0] = 50.0

    def open(self, t):
        self.old = pt.load(t["source"])
        self.flat, self.meta, self.cell = self.old["flat"], self.old["meta"], t["cell"]
        self.fixtures, self.at = self.old["fixture_names"].tolist(), (31, 69)
        self.back = pt.load(t["plate"])["flat"][0][31:38] if t.get("plate") else None

    def placed(self):
        return self.old["fixture_pos"], self.old["fixture_quat"]

    def table(self):
        return TABLE

    def near(self, at, reach):
        """这样东西最多投到画面的哪一块。"""
        d = (np.asarray(at, float) - POSE[0]) @ POSE[1]             # 右、上、后
        f, h = self.lens.focal, pd.SIZE / 2
        r, c, w = h + f * d[1] / d[2], h - f * d[0] / d[2], 1.6 * f * reach / max(-d[2] - reach, 0.05) + 3
        return tuple(slice(int(np.clip(v - w, 0, pd.SIZE)), int(np.clip(v + w, 0, pd.SIZE))) for v in (r, c))

    def disc(self, at, up, radius):
        k = self.near(at + [0, 0, up], radius)
        ray = self.ray[k]
        d = (at[2] + up - POSE[0][2]) / ray[..., 2]
        return k, np.where((d > 0) & (np.square(POSE[0][0] + ray[..., 0] * d - at[0]) + np.square(POSE[0][1] + ray[..., 1] * d - at[1]) <= radius ** 2), d, np.inf)

    def ball(self, at, radius):
        k = self.near(at, radius)
        ray, o = self.ray[k], POSE[0] - at
        a, b = np.square(ray).sum(-1), ray @ o
        q = b * b - a * (o @ o - radius ** 2)
        return k, np.where(q > 0, (-b - np.sqrt(np.maximum(q, 0))) / a, np.inf)

    def rod(self, at):
        """手下面那根竖着的细杆：离射线不到 5 毫米的像素。"""
        flat = self.ray[..., :2]
        d = ((at[:2] - POSE[0][:2]) * flat).sum(-1) / np.square(flat).sum(-1)
        p = POSE[0] + self.ray * d[..., None]
        return np.where((np.hypot(*(p[..., :2] - at[:2]).transpose(2, 0, 1)) < 0.005) & (p[..., 2] < at[2]) & (p[..., 2] > 0.5) & (d > 0), d, np.inf)

    def picture(self, flat, eef):
        q = lambda i: flat[10 + 7 * i:13 + 7 * i]
        depth, who = self.table_depth.copy(), np.full(self.table_depth.shape, 8, np.int8)
        for i, (k, d) in ((0, self.disc(q(3), 0.008, 0.07)), (1, self.disc(q(0), 0.04, 0.05)), (7, self.ball(eef + [0, 0, 0.08], 0.05))):
            hit = d < depth[k]
            depth[k][hit], who[k][hit] = d[hit], i
        rgb = np.stack([COLOR[who], (depth * 4000 % 256).astype(np.uint8), (depth * 100 % 256).astype(np.uint8)], -1)
        if "site" in self.wrong:
            depth = np.minimum(depth, self.rod(eef))
        depth = (0.5 + 0.1 * depth if "raw" in self.wrong else depth).astype(np.float32)
        return tuple(np.ascontiguousarray(v[::-1]) for v in (rgb, depth, who)) if "flip" in self.wrong else (rgb, depth, who)

    def shoot(self, n):
        f = pl.staged(self.flat, self.cell, n, self.at, self.back)
        m = max(n - 1, 0) if "late" in self.wrong else n
        rgb, depth, who = self.picture(pl.staged(self.flat, self.cell, m, self.at, self.back), self.old["state_eef_pos"][m])
        return {"rgb": rgb, "depth": depth, "who": who, "flat": f, "things": np.array([f[10 + 7 * i:13 + 7 * i] for i in range(4)])}


# ======================================================================
# 假眼睛：只看图
# ======================================================================
class Tracker:
    """照颜色圈：从框起步，跟框里最多的那一种（桌子不算）；从轮廓起步，跟轮廓里最多的那一种。圈的边照图里的内容歪一个像素；看不见的时候存在分数是负的。"""

    def __init__(self, time_):
        self.time, self.told = time_, None

    def start(self, box=None, outline=None):
        self.told, self.color = (box, outline), None

    def follow(self, rgb):
        self.time[0] += 0.019 + 0.004 * (int(rgb[::64, ::64, 1].sum()) % 7) + 0.05 * (int(rgb[::32, ::32, 2].sum()) % 61 == 0)
        a = rgb[..., 0]
        if self.color is None:
            box, outline = self.told
            part = a[outline] if outline is not None else a[int(box[1]):int(np.ceil(box[3])), int(box[0]):int(np.ceil(box[2]))].ravel()
            many = np.bincount(part, minlength=256)
            many[COLOR[8]] = 0
            self.color = int(many.argmax())
        m = a == self.color
        n = int(m.sum())
        if n and int(rgb[::16, ::16, 1].sum()) % 3 == 0:            # 有时候圈胖一圈
            m = ~pt_shrink(~m)
        return m, 5.0 if n >= 60 else -5.0


def pt_shrink(m):
    p = np.pad(m, 1, constant_values=True)
    return p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]


class Finder:
    """按名字找：盘子看得见 1,500 个像素以上才找得到。fool：没有盘子的时候，有些图会把碗当盘子（看图里的内容，不看别的）。bowl：一直把碗当盘子。"""

    def __init__(self, time_, fool=True, bowl=False):
        self.time, self.fool, self.bowl = time_, fool, bowl

    def __call__(self, rgb, names, target):
        self.time[0] += 0.12
        if tuple(names) != pd.NAMES or target != pd.TARGET:
            raise ValueError("名字不对")
        m = rgb[..., 0] == COLOR[1 if self.bowl else 0]
        sure = 0.7
        if m.sum() < 1500:
            m, sure = rgb[..., 0] == COLOR[1], 0.45
            if not (self.fool and m.any() and int(rgb[::16, ::16, 1].sum()) % 19 == 0):
                return None, float("nan"), [["black bowl", 0.6, pl.edges(m).tolist()]] if m.any() else []
        box = (pl.edges(m) + [-1.5, -1.0, 1.0, 0.5]).tolist()
        return box, sure, [["plate", sure, box]]


class Fake(pl.Link):
    """不另起进程；一样走管道的格式，一次一条。"""

    def __init__(self, finder, pid=1, space=place, **kw):
        self.time, self.finder = [0.0], finder
        self.eye = space.Eye(Tracker(self.time), None if finder is None else Finder(self.time, **kw), clock=lambda: self.time[0])
        self.hello, self.space = {"pid": pid, "find": finder or "none", "barred": []}, space

    def ask(self, head, **arrays):
        self.told[" ".join([head["do"], *sorted({*head, *arrays} - {"do"})])] += 1
        there, back = io.BytesIO(), io.BytesIO()
        self.space.put(there, head, **arrays)
        self.space.serve(self.eye, io.BufferedReader(io.BytesIO(there.getvalue())), back, lambda: {"barred": [], "memory": 0})
        back.seek(0)
        return self.space.get(back)


def one(t, world=None, link=None, watch=pl.watch, who=None):
    """假跑一份 → (存下的样子, 整张图)。"""
    arrays, told, whole = watch(world or World(), link or Fake(t["finder"], fool=t["episode"] % 5 != 0), t)
    text = json.dumps({**(who or stamp()), **t, **told, "seconds": 0.0}, ensure_ascii=False)
    return {**arrays, "meta": json.loads(text)}, whole


def stamp(commit="假的提交"):
    return {"git_commit": commit, "git_dirty": False, "weights": {k: v[0] for k, v in pd.WEIGHTS.items()}, "names": list(pd.NAMES), "target": pd.TARGET}


def item(t):
    """跑批那份清单的一项 → 核对那边的样子。"""
    return {"part": t["part"], "cell": t["cell"], "tier": t["tier"], "episode": t["episode"], "path": pd.path(t), "source": pt.source(t["cell"], t["episode"])}


# ======================================================================
# 手算例
# ======================================================================
class Script:
    """照写好的一串报：每一帧（存在分数，点数开方，深度）；换会话不影响。"""

    def __init__(self, said):
        self.said, self.n, self.starts = said, 0, []

    def start(self, box=None, outline=None):
        self.starts.append(self.n)

    def follow(self, rgb):
        score, side, _ = self.said[int(rgb[0, 0, 0])]
        m = np.zeros((40, 40), bool)
        m[1:side + 3, 1:side + 3] = side > 0                        # 收过以后正好 side × side
        return m, score


def told(said, found, T):
    """Eye 照写好的一串走 T 帧。found：哪几帧找得到。→ 各行、哪几帧新开了会话。"""
    s = Script(said)
    eye = place.Eye(s, lambda rgb, names, target: ([0, 0, 1, 1], 0.9, []) if int(rgb[0, 0, 0]) in found else (None, float("nan"), []))
    eye.begin(pd.NAMES, pd.TARGET, place.Lens(np.array([0.0, 0.0, 2.0]), np.eye(3), 90.0, 40))
    rows = []
    for n in range(T):
        s.n = n
        rgb = np.full((40, 40, 3), n, np.uint8)
        rows.append(eye.see(rgb, np.full((40, 40), said[n][2] if n < len(said) else 1.0, np.float32))[0])
    return rows, s.starts


def by_hand():
    """→ [(项, 对不对, 说明)]。每一个数都是先手算好写在这里的。"""
    out = []
    add = lambda name, ok, text="": out.append((name, bool(ok), text))
    good, gone, few = (5.0, 15, 1.0), (-1.0, 15, 1.0), (5.0, 14, 1.0)      # 225 点；存在分数是负的；196 点
    # 什么时候找
    rows, starts = told([good] * 60, set(), 45)
    add("找：一直找不到，在 0、10、20、30、40 帧找，一直报没找到，没有位置", [r["n"] for r in rows if r["looked"]] == [0, 10, 20, 30, 40] and {r["why"] for r in rows} == {1} and all(r["of"] == -1 and np.isnan(r["pos"]).all() for r in rows) and not starts)
    rows, starts = told([good] * 5 + [gone] * 60, {0}, 50)
    add("找：末次新鲜在第 4 帧、上次找在第 0 帧，以后一直没有，在 14、24、34、44 帧找；手上的一直是第 4 帧的", [r["n"] for r in rows if r["looked"]] == [0, 14, 24, 34, 44] and rows[49]["of"] == 4 and starts == [0] and {r["why"] for r in rows[5:]} == {2})
    rows, starts = told([gone] * 10 + [good] * 60, {0, 10}, 12)
    add("找：第 0 帧找到但不新鲜，从来没有过新鲜，第 10 帧再找；找到了当帧从新会话报", [r["n"] for r in rows if r["looked"]] == [0, 10] and starts == [0, 10] and rows[10]["fresh"] and rows[10]["of"] == 10)
    rows, starts = told([good] * 3 + [gone] * 9 + [good] * 2 + [gone] * 30, {0}, 40)
    add("找：第 12 帧没找到、旧会话还在接着跟，第 12、13 帧自己回来了；末次新鲜 13，下一次找在 23、33", [r["n"] for r in rows if r["looked"]] == [0, 12, 23, 33] and rows[12]["fresh"] and not rows[12]["found"] and starts == [0])
    rows, starts = told([gone] * 3 + [good] * 2 + [gone] * 30, {0}, 30)
    add("找：新鲜在第 3、4 帧，上次找在第 0 帧：两只钟都满才找，第 14 帧，不是第 10 帧", [r["n"] for r in rows if r["looked"]] == [0, 14, 24])
    # 历史最大：深度 1、2 米，焦距 20，面积 = 点数 × 深度² / 400
    seq = [good, (5.0, 15, 0.9), (5.0, 15, 0.89), (5.0, 14, 9.0), (0.0, 15, 9.0), (5.0, 20, 1.0), good, (5.0, 18, 1.0), (5.0, 17, 1.0)]
    rows, _ = told(seq, {0}, 9)
    want = [(0, 0, 0.5625), (0, 0, 0.5625), (4, 0, 0.5625), (3, 0, 0.5625), (2, 0, 0.5625), (0, 5, 1.0), (4, 5, 1.0), (0, 5, 1.0), (4, 5, 1.0)]
    add("历史最大：第 0 帧 0.5625；0.81 倍新鲜，0.79 倍挡住；点不够、不在了的再大也不更新；第 5 帧 1.0 更新；以后 0.5625、0.7225 挡住，0.81 新鲜", [(r["why"], r["big_of"], round(r["big"], 9)) for r in rows] == want, str([(r["why"], r["big_of"]) for r in rows]))
    rows, starts = told([(5.0, 30, 1.0)] + [good] * 30, {0, 10, 20}, 25)
    add("历史最大：第一眼圈大了（2.25），以后 0.5625 一直算挡住；第 10、20 帧重找、新开会话也不清", {r["why"] for r in rows[1:]} == {4} and starts == [0, 10, 20] and all((r["big_of"], round(r["big"], 9)) == (0, 2.25) for r in rows))
    rows, _ = told([(5.0, 15, 1.0), (5.0, 15, float(np.sqrt(0.8)) + 1e-6), few], {0}, 3)
    add("有效：正好多一点八成算新鲜；196 点算点太少", [r["why"] for r in rows] == [0, 0, 3])
    # 手上的数
    add("过期：第 3 帧的数，第 7 步还能用，第 8 步过期；从来没有的不能用", [place.in_hand(3, n) for n in (3, 7, 8)] == [True, True, False] and not place.in_hand(-1, 0))
    add("收 1 像素：贴边的一圈也收掉；一个像素宽的没有了", place.shrink(np.ones((6, 6), bool)).sum() == 16 and np.array_equal(place.shrink(np.pad(np.ones((3, 3), bool), 2)), np.pad(np.ones((1, 1), bool), 3)) and not place.shrink(np.eye(9)).any())
    # 主窗：碗从 0.5 米走近，第 9 步起不到 0.1 米
    num, T = pt.rules(), 14
    o = np.zeros((T, 4, 3))
    o[:, 0, 0] = [0.5] * 6 + [0.4, 0.3, 0.2, 0.09, 0.05, 0.2, 0.3, 0.3]
    old = lambda o, over, c: {"state_obj_pos": o, "walk_over": np.array(over, bool), "meta": {"walk": {"changed": c}}}
    no = [False] * (T - 1)
    add("主窗：第 5 步换，第 5～8 步门开着、第 9 步关（以后远了也不再开）→ 第 5～8 步", pt.window(old(o, no, 5)) == (5, 8))
    add("主窗：换的那一步就近了 → 只有那一步", pt.window(old(np.zeros((T, 4, 3)), no, 5)) == (5, 5))
    add("主窗：第 7 步张爪 → 第 5～6 步；正好 0.1 米不算近", pt.window(old(o, [i == 6 for i in range(T - 1)], 5)) == (5, 6) and pt.window(old(np.where(o == 0.09, 0.1, o), no, 5)) == (5, 9))
    p = o.copy()
    p[7:, 3, 1] = 0.001
    p[8:, 3, 1] = 0.0025
    seen, door = pt.follow(p, no, 5, lambda n: p[n, 3], num.near, num.dead)
    add("认：正好动 1 毫米不算，2.5 毫米才重新认；门关了以后不再认", seen[:, 1].tolist() == [0, 0, 0] + [0.0025] * 6 and door.tolist() == [True] * 4 + [False] * 5)
    seen, door = pt.follow(o, no, 5, lambda n: None if n < 8 else np.array([0.0, 0.0, 0.0]), num.near, num.dead)
    add("重放：换的那一步没有数，等到第 8 步头一次有数才认；门到第 9 步才关", np.isnan(seen[:3]).all() and seen[3:].tolist() == [[0, 0]] * 6 and door.tolist() == [True] * 4 + [False] * 5)
    seen, door = pt.follow(o, [i == 5 for i in range(T - 1)], 5, lambda n: None if n < 8 else np.zeros(3), num.near, num.dead)
    add("重放：还没认到就张爪了 → 一直认不到", np.isnan(seen).all() and door.tolist() == [True] + [False] * 8)
    # 第一帧就没有、差多少正好到线
    rec = {"of": np.array([-1, -1, 2, 2, 2, 2, 2, 2]), "far": None}
    kind = lambda of, n, gap: 1 if of < 0 else 2 if n - of > num.keep else 0 if gap <= num.off / 1000 else 3
    add("对不对：没有数；第 2 帧的数到第 6 步还算、第 7 步过期；正好 10 毫米算对，多一点不算", [kind(of, n, 0.0) for n, of in enumerate(rec["of"])] == [1, 1, 0, 0, 0, 0, 0, 2] and [kind(0, 0, g) for g in (0.010, float(np.nextafter(0.010, 1)))] == [0, 3])
    # 判据
    full = dict.fromkeys(pt.CELLS, 120)
    base = {"clear": full, "ring": full, "fast": (19, 20), "none": 38, "quiet": 38, "back": 36}
    line = lambda **kw: pt.verdict(**(base | kw), num=num)
    low = lambda c, k: full | {c: k}
    cases = [(line(), "都过"), (line(clear=dict.fromkeys(pt.CELLS, 114)), "都过"), *((line(clear=low(c, 113)), "一圈好过") for c in pt.CELLS), (line(clear=low("slide", 113), ring=low("here", 113)), "一圈好没过"), (line(clear=low("moved", 113), fast=(0, 9), none=0), "一圈好过"), (line(fast=(18, 20)), "二"), (line(fast=(0, 0)), "二"), (line(fast=(949, 1000)), "二"), (line(fast=(950, 1000)), "都过"),
             (line(none=37), "三"), (line(quiet=37), "三"), (line(back=35), "三"), (line(fast=(1, 9), back=0), "二三")]
    add("三条判据、怎么走：每一行都有，线上的正好过、差一个就不过；一帧都没有算没过", all(v["走"] == w and v["说"] == pt.GO[w] for v, w in cases) and {w for _, w in cases} == set(pt.GO), f"{len(cases)} 例")
    pick = [({"gdino": 0, "owl": 0}, {"gdino": 0, "owl": 0}, "gdino"), ({"gdino": 1, "owl": 0}, {"gdino": 0, "owl": 0}, "owl"), ({"gdino": 1, "owl": 0}, {"gdino": 0, "owl": 1}, "gdino"), ({"gdino": 0, "owl": 1}, {"gdino": 1, "owl": 0}, "owl"), ({"gdino": 5, "owl": 4}, {"gdino": 0, "owl": 20}, "owl"), ({"gdino": 4, "owl": 5}, {"gdino": 20, "owl": 0}, "gdino"), ({"gdino": 5, "owl": 6}, {"gdino": 0, "owl": 0}, None)]
    add("选模型：少的留；平手留误报少的；再平手留 Grounding DINO；认错 5 份的去掉，两个都去掉就停", all(pt.choose(a, b, num) == c for a, b, c in pick), f"{len(pick)} 例")
    add("积压：每 50 毫秒来一张；一张花 0.16 秒，报完时第 1、2、3 张到了；都快就没有", pt.backlog([0.16, 0.01, 0.01, 0.01, 0.01], 0.05) == 3 and pt.backlog([0.01] * 9, 0.05) == 0 and pt.backlog([0.051] * 3, 0.05) == 1)
    m = np.zeros((9, 9), bool)
    m[2:5, 3:7] = True
    add("框：照像素的边；交并比手算 6/18；没有框是 0", pl.edges(m).tolist() == [3, 2, 7, 5] and pl.overlap([3, 2, 7, 5], [5, 2, 9, 5]) == 6 / 18 and pl.overlap([3, 2, 7, 5], [np.nan] * 4) == 0.0 and pl.overlap([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0)
    # 摆盘子
    f = np.arange(79 * 30, dtype=float).reshape(30, 79)
    s = [pl.staged(f, "gone", n, (31, 69), np.full(7, -1.0)) for n in range(30)]
    ok = all(np.array_equal(s[n], f[n]) for n in range(5)) and all(s[n][33] == f[n][33] - 5 and np.array_equal(np.delete(s[n], 33), np.delete(f[n], 33)) for n in range(5, 25)) and all((s[n][31:38] == -1).all() and not s[n][69:75].any() and np.array_equal(np.delete(s[n], [*range(31, 38), *range(69, 75)]), np.delete(f[n], [*range(31, 38), *range(69, 75)])) for n in range(25, 30))
    add("拿走又放回：第 0～4 帧不动，第 5～24 帧只少 5 米，第 25 帧起七个数固定、速度 0，别的一个没动", ok and np.array_equal(pl.staged(f, "none", 3, (31, 69))[33], f[3][33] - 5) and np.array_equal(pl.staged(f, "here", 9, (31, 69)), f[9]))
    # 管道：不收别的
    eye = Fake("gdino")
    eye.begin(*POSE, pd.SIZE)
    blank = np.zeros((pd.SIZE, pd.SIZE, 3), np.uint8), np.ones((pd.SIZE, pd.SIZE), np.float32), np.ones((pd.SIZE, pd.SIZE), bool)
    refused = 0
    for head, arrays in (({"do": "see"}, {"rgb": blank[0], "depth": blank[1], "outline": blank[2]}), ({"do": "see", "episode": 3}, {"rgb": blank[0], "depth": blank[1]}), ({"do": "see"}, {"rgb": blank[0], "depth": blank[1], "plate": np.zeros(3)}), ({"do": "tell"}, {})):
        try:
            eye.ask(head, **arrays)
        except ValueError:
            refused += 1
    ring = Fake(None)
    ring.begin(*POSE, pd.SIZE)
    try:
        ring.see(*blank[:2])
    except ValueError:
        refused += 1
    ring.see(*blank)
    try:
        ring.see(*blank)
    except ValueError:
        refused += 1
    add("眼睛不收别的：名字档送真轮廓、多送编号、多送真盘子、不认识的话，圈好档第 0 帧不送、第 1 帧又送，都报错", refused == 6, f"{refused} 种")
    # 拿走又放回，走整条线
    t = pd.task("gone", "gone", "name", 61) | {"finder": "gdino"}
    rec, _ = one(t, link=Fake("gdino", fool=False))
    r = pt.brief(rec, item(t), pt.load(t["source"]), num)
    looks = np.flatnonzero(rec["looked"])[:4].tolist()
    add("拿走又放回：第 5 帧起不在了，末次新鲜第 4 帧，第 14、24 帧找不到，旧会话第 25 帧自己又认出来，位置是新的", looks[:3] == [0, 14, 24] and set(rec["why"][5:25]) == {2} and rec["fresh"][25] and r["all three"] and r["back_at"] == 25 and r["grace"] == 0 and r["back_far"] < 5, f"找在 {looks}，放回后差 {r['back_far']:.2f} 毫米")
    return out


# ======================================================================
# 故意弄错
# ======================================================================
def lens_faults(world, space=place, ids=(0, 7, 50)):
    """设计第 8 节第 3 条在假场面里走一遍 → 哪几条不过。"""
    num, bad, side = pt.rules(), set(), []
    for c in ("here", "moved"):
        for e in ids:
            world.open({"cell": c, "source": pd.source(c, e)})
            k = world.meta["walk"]["changed"]
            for n in (0, k, k + 6, k + 12):
                s, cam = world.shoot(n), (*world.cam.pose(), pd.SIZE)
                lens, outline = space.Lens(*cam), s["who"] == 0
                if n == 0:
                    for way in (pt.straight, lambda c_, row, col, lens=lens: lens.rays(row, col)):
                        bad |= {"3. 桌面"} if pt.table_off(s["depth"], s["who"], cam, TABLE, num, way)[0] else set()
                    side.append(pt.side_off(space.gauge(outline, s["depth"], lens)[0], s["things"][3], cam))
                bad |= {"3. 高度"} if pt.heights(s["depth"], outline, s["things"][3], cam, num)[2] else set()
    return bad | (set() if abs(np.mean(side)) < num.side else {"3. 左右"})


def shot_faults(world):
    """第 2 条在假场面里：另一个好的场面当“当场拍”。"""
    good, bad = World(), set()
    for w in (good, world):
        w.open({"cell": "slide", "source": pd.source("slide", 10)})
    k = good.meta["walk"]["changed"] + 5
    s = good.shoot(k)
    stop = {"flat": good.flat[k], "after": good.flat[k], "rgb": s["rgb"], "depth": s["depth"], "truth": s["who"] == 0}
    shots = [(v["rgb"], v["depth"], v["who"] == 0) for v in (world.shoot(i) for i in (k, k - 1, k + 1))]
    return {"2. 当场拍"} if pt.same_shot(stop, world.old, k, *shots) else bad


def record_faults(rec, t, stats=pt, plan=None):
    """一份记录照正式的核法核 → 哪几条不过。"""
    x, num, other = item(t), pt.rules(), script()
    old = pt.load(x["source"])
    back = pt.load(pt.source("moved", t["episode"]))["flat"][0][31:38] if t["cell"] == "gone" else None
    bad = {"9. 齐全（是不是这一局）"} if pt.sourced(rec, x, plan or {"commit": "假的提交", "weights": stamp()["weights"], "finder": t["finder"]}, num) else set()
    bad |= {"1. 摆回去"} if pt.put_back(rec, old, t["cell"], back, num) else set()
    bad |= {"5. 送过什么"} if pt.told_right(rec, x) else set()
    d = other.compare(rec, other.frames(rec, t["tier"] == "true"))
    bad |= {f"7. 逐帧复算（{d[0]}）"} if d else set()
    a = stats.brief(rec, x, old, num)
    with tempfile.TemporaryDirectory() as tmp:                      # 复算那份读文件：存一份给它
        p = Path(tmp) / x["path"]
        p.parent.mkdir(parents=True)
        np.savez(p, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(rec["meta"])))
        b = other.job((tmp, (x["part"], pt.FOLDER[x["part"]], x["cell"], x["tier"], x["episode"])))
    if "kind" in a:
        bad |= {"7. 主窗"} if (a["c"], a["last"]) != (b["c"], b["last"]) else set()
        bad |= {"7. 手上的数"} if a["kind"].tolist() != b["kinds"] else set()
    return bad


def peek_faults(t, watch=pl.watch):
    """第 4 条在假场面里：正式的一份、从换目标下一帧起换成乱码的一份。"""
    main, _ = one(t, watch=watch)
    again, _ = one(t | {"cut": "c", "part": "peek"}, link=Fake(t["finder"], pid=2, fool=t["episode"] % 5 != 0), watch=watch)
    return {"4. 没有偷看"} if pt.no_peek(again, main)[0] else set()


TODO = []                                                           # 故意弄错的那几种：(弄错了什么, 怎么走, 该由哪一条抓住)；分进程的时候照编号取


def tried(i):
    what, f, want = TODO[i]
    try:
        got = f()
    except Exception as e:                                          # 跑到报错的不算抓住
        return what, f"报错了，不算：{type(e).__name__} {e}"[:120], False
    return what, "、".join(sorted(got)) or "没有抓住", any(g.startswith(want) for g in got) if want else not got


def faults(n_jobs=14):
    """→ [(弄错了什么, 抓住它的几条, 抓住没有)]。先拿没弄错的走一遍，一条都不许响。"""
    TODO.clear()
    name = lambda c, e, tier="name": pd.task(tier, c, tier, e) | {"finder": None if tier == "true" else "gdino"}
    A, B, G, C = name("slide", 10), name("moved", 57), pd.task("gone", "gone", "name", 63) | {"finder": "gdino"}, name("here", 12, "true")

    add = lambda what, f, want: TODO.append((what, f, want))
    for k, f in enumerate((lambda: lens_faults(World()), lambda: shot_faults(World()), *(lambda t=t: record_faults(one(t)[0], t) for t in (A, B, G, C)), lambda: peek_faults(A), lambda: peek_faults(C))):
        add(f"什么都没弄错（{k + 1}）：一条都不许响", f, None)
    # 设计第 8 节第 8 条
    add("图没翻正", lambda: lens_faults(World({"flip"})), "3.")
    add("上下少半格", lambda: lens_faults(World(), twisted(place, "np.asarray(row, float) + 0.5", "np.asarray(row, float)")), "3. 桌面")
    add("左右少半格", lambda: lens_faults(World(), twisted(place, "np.asarray(col, float) + 0.5", "np.asarray(col, float)")), "3. 左右")
    add("深度没换成米", lambda: lens_faults(World({"raw"})), "3.")
    add("深度画了 site", lambda: lens_faults(World({"site"})), "3. 高度")
    add("图晚一步", lambda: shot_faults(World({"late"})), "2.")

    def bowl():
        rec, _ = one(A, link=Fake("gdino", bowl=True))
        r = pt.brief(rec, item(A), pt.load(A["source"]))
        return ({"判据一（这一局不算看准）"} if not r["clear"] else set()) | ({"第一帧认错"} if not r["first"]["right"] else set()) | ({"圈落在谁身上"} if np.argmax(r["ring_on"]) == 1 else set())
    add("圈的是碗", bowl, "判据一")
    source_ = lambda mod, a, b, t, **kw: lambda: record_faults(one(t, link=Fake(t["finder"], space=twisted(mod, a, b), fool=True))[0], t, **kw)
    # 要有“遮住很久、重找过”的一份：从第 20 帧起手挡住盘子
    blocked = lambda t, space=place: one(t, world=Hidden(20, 45), link=Fake(t["finder"], space=space, fool=False))[0]
    blind = lambda t, stats: record_faults(one(t, world=Hidden(48, 70), link=Fake(t["finder"], fool=False))[0], t, stats=stats)
    add("最大面积重找时清掉了", lambda: record_faults(blocked(A, twisted(place, "                self.tracker.start(box=box)\n", "                self.tracker.start(box=box)\n                note.big = 0.0\n")), A), "7. 逐帧")
    add("沿用的当新鲜", lambda: record_faults(blocked(A, twisted(place, '"fresh": why == FRESH', '"fresh": note.fresh >= 0')), A), "7. 逐帧")
    add("超过 4 步还算", lambda: blind(A, twisted(pt, "w - of[w] > num.keep", "w - of[w] > num.keep + 3")), "7. 手上的数")
    add("关门那一步也算", lambda: record_faults(one(A)[0], A, stats=twisted(pt, "int(door.sum()) - 1)", "int(door.sum()))")), "7. 主窗")
    add("拿真值当眼睛的数", lambda: record_faults(one(A, watch=twisted(pl, "        rows.append(row)\n", '        row["pos"] = s["things"][3].tolist()\n        rows.append(row)\n').watch)[0], A), "7. 逐帧")
    add("后面的帧漏进来", lambda: peek_faults(A, twisted(pl, 'link.see(s["rgb"], s["depth"],', 'link.see(shots[min(n + 1, len(shots) - 1)]["rgb"], s["depth"],').watch), "4.")
    add("编号错位", lambda: record_faults(one(A | {"source": pd.source("slide", 11)})[0], A), "1. 摆回去")
    # 另加的
    add("没有收 1 像素", source_(place, "    m = shrink(mask)\n", "    m = np.asarray(mask, bool)\n", A), "7. 逐帧")
    add("两只钟少等一帧", lambda: record_faults(blocked(A, twisted(place, "n - k >= WAIT", "n - k >= WAIT - 1")), A), "7. 逐帧")
    add("只看一只钟", lambda: record_faults(blocked(A, twisted(place, "for k in (self.fresh, self.find))", "for k in (self.find,))")), A), "7. 逐帧")
    add("看得见几成的线放低到七成", lambda: record_faults(one(A, world=Hidden(48, 70, 0.25), link=Fake("gdino", space=twisted(place, "0.8, 10, 4", "0.7, 10, 4"), fool=False))[0], A), "7. 逐帧")
    add("面积没有除对（只除一次焦距）", source_(place, "/ lens.focal ** 2)", "/ lens.focal)", A), "7. 逐帧")
    add("平均的是没翻正的行", source_(place, "        row, col = np.nonzero(mask)\n", "        row, col = np.nonzero(mask[::-1])\n", A), "7. 逐帧")
    add("拿走的那几帧晚了一帧", lambda: record_faults(one(G, watch=twisted(pl, "pd.AWAY <= n < pd.BACK", "pd.AWAY < n < pd.BACK").watch, world=Late())[0], G), "1. 摆回去")
    add("把真轮廓也送给了名字档的下一帧以外的地方：记下的送过什么多了一样", lambda: record_faults(poke(one(A)[0], lambda r: r["meta"]["sent"].update({"see depth plate rgb": 1})), A), "5.")
    for what, f, want in (("存下的整份状态差一个末位", lambda r: r["flat"].__setitem__((7, 12), np.nextafter(r["flat"][7, 12], 9)), "1. 摆回去"), ("设施差一个末位", lambda r: r["fixture_pos"].__setitem__((1, 0), np.nextafter(r["fixture_pos"][1, 0], 9)), "1. 摆回去"), ("真盘子换成了碗", lambda r: r["plate"].__setitem__(slice(None), r["things"][:, 0]), "1. 摆回去"),
                          ("圈少了一个像素", lambda r: r["ring"].__setitem__((3, int(np.flatnonzero(r["ring"][3])[90])), 0), "7."), ("圈里的深度改了一个", lambda r: r["inside"].__setitem__(5000, r["inside"][5000] + 0.01), "7."), ("存在分数改成负的", lambda r: r["score"].__setitem__(30, -1.0), "7."), ("找了没有改了一帧", lambda r: r["looked"].__setitem__(9, True), "7."), ("历史最大的来源改了", lambda r: r["big_of"].__setitem__(40, 39), "7."),
                          ("位置差 2 纳米", lambda r: r["pos"].__setitem__((30, 0), r["pos"][30, 0] + 2e-9), "7."), ("提交不对", lambda r: r["meta"].update(git_commit="别的"), "9."), ("有没提交的改动", lambda r: r["meta"].update(git_dirty=True), "9."), ("用的是另一个认名字的", lambda r: r["meta"].update(finder="owl"), "9."), ("眼睛的进程里有 MuJoCo", lambda r: r["meta"]["last"].update(barred=["mujoco"]), "5.")):
        add(f"改记录：{what}", lambda f=f: record_faults(poke(one(A)[0], f), A), want)

    def two(f):
        a, b = one(name("slide", 10))[0], poke(one(name("slide", 10, "true"))[0], f)
        return {"5. 同一批图"} if pt.twins(b, a) else set()
    add("什么都没弄错（9）：圈好档和名字档是同一批图，不许响", lambda: two(lambda r: None), None)
    add("改记录：圈好档有一帧深度不同", lambda: two(lambda r: r["depth_sha"].__setitem__(50, "0" * 16)), "5.")

    def shown(by=1, n=74, shift=0, sha=None, drop=False):
        """修订那一条：slide 012 第 74 帧，两张图自己作证。"""
        w, z = World(), Shaky({74}, 1 if by == 0 else by)
        for v in (w, z):
            v.open({"cell": "slide", "source": pd.source("slide", 12)})
        a, b = w.shoot(74), z.shoot(74)
        two = [w.shoot(n + shift)["rgb"], z.shoot(n)["rgb"] if not shift else shaken(w.shoot(n + shift)["rgb"])]
        two = two[:1] if drop else two[:1] * 2 if by == 0 else two
        return {"5. 圈好档重画的彩色"} if pt.proof(np.stack(two), sha or (pl.digest(a["rgb"]), pl.digest(b["rgb"])), a["who"] == 0)[0] else set()
    add("什么都没弄错（10）：放行的一帧，两张图都对得上、差 1 级，不许响", shown, None)
    for what, kw in (("彩色差 2 级", {"by": 2}), ("证据放成相邻那一帧的图", {"shift": 1}), ("两张放的是同一张图", {"by": 0}), ("只有一张图", {"drop": True}), ("摘要对不上存的", {"sha": ("0" * 16, "1" * 16)})):
        add(f"修订那一条：{what}", lambda kw=kw: shown(**kw), "5.")
    add("改记录：圈好档有一帧真轮廓不同", lambda: two(lambda r: r["truth"].__setitem__((50, 0), 1)), "5.")
    with get_context("fork").Pool(n_jobs) as pool:
        return pool.map(tried, range(len(TODO)), chunksize=1)


class Hidden(World):
    """第 a～b 帧有一只大手挡住盘子（part：挡住画面里盘子右边几成；1 = 全挡）。"""

    def __init__(self, a, b, part=1.0):
        super().__init__()
        self.a, self.b, self.part = a, b, part

    def shoot(self, n):
        s = super().shoot(n)
        plate = s["who"] == 0
        if self.a <= n <= self.b and plate.any():
            c = np.nonzero(plate)[1]
            hit = plate & (np.arange(pd.SIZE) >= np.quantile(c, 1 - self.part))
            s["who"][hit], s["rgb"][hit, 0], s["depth"][hit] = 7, COLOR[7], 0.6
        return s


class Late(World):
    """拿走、放回照改过的 staged 摆（故意弄错用）：状态也从那里来。"""

    def shoot(self, n):
        s = super().shoot(n)
        if self.cell == "gone" and n == pd.AWAY:
            f = np.array(self.flat[n])
            s["flat"], s["things"] = f, np.array([f[10 + 7 * i:13 + 7 * i] for i in range(4)])
        return s


def poke(rec, f):
    rec = {k: json.loads(json.dumps(v)) if k == "meta" else np.array(v) for k, v in rec.items()}
    f(rec)
    return rec


# ======================================================================
# 假批次：照登记的清单从头走
# ======================================================================
WORLD = {}
SPOT = (213, 414, 2)                                                # 假的抖动：这个像素的第三层差几级，假眼睛看不到它


class Shaky(World):
    """有几帧的彩色差一点，像显卡画彩色时的抖动。"""

    def __init__(self, frames, by=1):
        super().__init__()
        self.frames, self.by = set(frames), by

    def shoot(self, n):
        s = super().shoot(n)
        if n in self.frames:
            s["rgb"][SPOT] = shaken(s["rgb"], self.by)[SPOT]
        return s


def shaken(rgb, by=1):
    out = np.array(rgb)
    out[SPOT] = out[SPOT] + by if out[SPOT] < 128 else out[SPOT] - by
    return out


def fake_twins(base, c, e, n, by=1, shift=0):
    """假的证据：两种样子各一张。shift：放成旁边哪一帧的。"""
    w = World()
    w.open({"cell": c, "source": pd.source(c, e)})
    rgb = w.shoot(n + shift)["rgb"]
    p = Path(base) / f"twins/{c}_ep{e:03d}_n{n:03d}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, two=np.stack([rgb, shaken(rgb, by)]))


def fake_one(base, commit, t):
    world, shaky = WORLD.setdefault("w", World()), [n for c, e, n in pt.let_through() if t["tier"] == pd.TRUE and t["part"] == pd.TRUE and (c, e) == (t["cell"], t["episode"])]
    if shaky:
        world = Shaky(shaky)
    rec, whole = one(t, world, Fake(t["finder"], pid={"peek": 2}.get(t["part"], 1), fool=t["episode"] % 5 != 0), who=stamp(commit))
    p = Path(base) / pd.path(t)
    if whole is not None:
        (p.parent.parent / "full").mkdir(parents=True, exist_ok=True)
        np.savez(p.parent.parent / "full" / p.name, **whole)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(rec["meta"], ensure_ascii=False)))
    return len(rec["n"])


def whole_batch(run, n_jobs=14):
    """run：入口脚本那个模块。→ [(项, 过没有, 说明)]。"""
    keep, out = {k: getattr(run, k) for k in ("BASE", "needs", "golden_same", "weights", "but_finder", "code_since")}, []
    clean, finder = run.batch.need_clean, pd.FINDER
    commit = "假" * 40
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        try:
            run.BASE, run.needs, run.golden_same, run.weights, run.but_finder, run.code_since, run.batch.need_clean, pd.FINDER = base, lambda *a: None, lambda: (True, "假的"), lambda: [], lambda *a: True, lambda *a: (True, "假的"), lambda: None, "gdino"
            jobs = [t for p in (*pd.PARTS, "peek") for t in pd.tasks(p)]
            for p in (*pd.PARTS, "peek"):
                d = base / pd.DIR[p]
                d.mkdir(parents=True, exist_ok=True)
                (d / f"plan_{p}.json").write_text(json.dumps({"part": p, "commit": commit, "finder": None if p == "dev" else "gdino", "weights": stamp()["weights"], "tasks": pd.tasks(p)}))
                (d / f"queue_{p}.jsonl").write_text(json.dumps({"wall": 1, "jobs": 1, "card before": []}) + "\n")
            t0 = time.time()
            with Pool(n_jobs) as pool:
                frames = pool.map(partial(fake_one, tmp, commit), jobs, chunksize=2)
            for t in pd.tasks("live"):                              # 只看清单齐不齐
                (base / pd.path(t)).parent.mkdir(parents=True, exist_ok=True)
                (base / pd.path(t)).write_bytes(b"")
            for c, e, n in pt.let_through():
                fake_twins(tmp, c, e, n)
            for d in ("check", "synth", run.AFRESH):
                (base / d).mkdir()
                (base / d / "report.json").write_text(json.dumps({"passed": True, "commit": commit, "items": [], "mutants": 0}))
            said = io.StringIO()

            def quiet(f):
                said.seek(0)
                said.truncate()
                with contextlib.redirect_stdout(said):
                    return f()
            ok = quiet(lambda: run.pick_finder(n_jobs))
            out.append(("假批次：开发核过、照登记 h 定下一个", ok and pt.load is not None and json.loads((base / "dev/pick.json").read_text())["finder"] == "gdino", said.getvalue().strip().splitlines()[0]))
            ok = quiet(lambda: run.verify(n_jobs))
            lines = [x for x in said.getvalue().splitlines() if "不通过" in x or x.startswith("- ")]
            R = json.loads((base / "report/report.json").read_text())["R"] if ok else {}
            out.append((f"假批次：照登记的清单 {len(jobs):,} 份、{sum(frames):,} 帧从头走完，核对全过，出了报表", ok, f"{time.time() - t0:.0f} 秒；三条判据 {R.get('判')}" if ok else "；".join(lines[:4])))
            if ok:
                text = (base / "report/report.md").read_text()
                counts = Counter(h for t in ("名字档", "圈好档") for c in pt.CELLS for h, v in R["三格"][f"{t} {pt.SAY[c]}"]["步 几种"].items() if v)
                out.append(("假批次里每一种都有：没有数或过期或差太多、误报、重找、对不上的历史最大", bool(R["没有盘子"]["误报"]) and len(counts) >= 2 and sum(v["找"] for v in R["重找"].values()) > 0 and sum(v["对不上"] for v in R["没量到的帧"].values()) > 0 and "None" not in re.sub(r"\[.*?\]", "", text), f"手上的数有 {sorted(counts)}；误报 {len(R['没有盘子']['误报'])} 局"))
                shutil.move(base / "report", base / "kept")

            def broken(what, do, undo, want):
                do()
                try:
                    passed = quiet(lambda: run.verify(n_jobs))
                    hit = [x for x in said.getvalue().splitlines() if "**不通过**" in x]
                    out.append((f"弄坏假批次：{what} → 停，不写报表", not passed and any(want in h for h in hit) and not (base / "report").exists(), "；".join(h.split("|")[1].strip()[:40] for h in hit)))
                finally:
                    undo()
            a, b, c = base / "main/steps/moved_name_ep033.npz", base / "none/steps/none_name_ep020.npz", base / "main/steps/here_true_ep044.npz"
            away = base / "away.npz"
            if ok:
                broken("少一份", lambda: a.rename(away), lambda: away.rename(a), "齐全")
                broken("多一份", lambda: shutil.copy(a, a.with_name("moved_name_ep080.npz")), lambda: a.with_name("moved_name_ep080.npz").unlink(), "没有多出来的")
                broken("两份换了名字", lambda: (b.rename(away), (base / "none/steps/none_name_ep021.npz").rename(b), away.rename(base / "none/steps/none_name_ep021.npz")), lambda: (b.rename(away), (base / "none/steps/none_name_ep021.npz").rename(b), away.rename(base / "none/steps/none_name_ep021.npz")), "齐全")

                def tamper():
                    shutil.copy(c, away)
                    r = pt.load(c)
                    r["count"][60] += 1
                    np.savez_compressed(c, **{k: v for k, v in r.items() if k != "meta"}, meta=np.array(json.dumps(r["meta"], ensure_ascii=False)))
                broken("一帧的点数加 1", tamper, lambda: shutil.move(away, c), "7.")
                # 修订那一条：彩色差 2 级、没有证据、证据放成相邻那一帧的、多一帧
                (c1, e1, n1), good = pt.let_through()[0], base / "good.npz"
                proof_, true_ = base / f"twins/{c1}_ep{e1:03d}_n{n1:03d}.npz", base / f"main/steps/{c1}_true_ep{e1:03d}.npz"

                def resha(path, n, sha):
                    r = pt.load(path)
                    r["rgb_sha"][n] = sha
                    np.savez_compressed(path, **{k: v for k, v in r.items() if k != "meta"}, meta=np.array(json.dumps(r["meta"], ensure_ascii=False)))

                def two_levels():
                    shutil.copy(proof_, good)
                    shutil.copy(true_, away)
                    fake_twins(tmp, c1, e1, n1, by=2)
                    with np.load(proof_) as z:
                        resha(true_, n1, pl.digest(z["two"][1]))

                def undo_two():
                    shutil.move(good, proof_)
                    shutil.move(away, true_)
                broken("放行的一帧彩色差 2 级，摘要都对得上", two_levels, undo_two, "5. 圈好档重画的彩色")
                broken("放行的一帧没有证据", lambda: proof_.rename(good), lambda: good.rename(proof_), "5. 圈好档重画的彩色")
                broken("证据放成相邻那一帧的图", lambda: (shutil.copy(proof_, good), fake_twins(tmp, c1, e1, n1, shift=1)), lambda: shutil.move(good, proof_), "5. 圈好档重画的彩色")
                broken("名单以外多一帧彩色不同", lambda: (shutil.copy(true_, away), resha(true_, n1 + 1, "0" * 16)), lambda: shutil.move(away, true_), "5. 圈好档重画的彩色")
                was = pt.brief
                broken("报表那边把过期的算成对", lambda: setattr(pt, "brief", twisted(pt, "w - of[w] > num.keep", "w - of[w] > 99").brief), lambda: setattr(pt, "brief", was), "7. 另写的脚本重算报表")
        finally:
            run.batch.need_clean, pd.FINDER = clean, finder
            for k, v in keep.items():
                setattr(run, k, v)
    return out


def main(out=None, run=None):
    """合成检查。给了 out、run（入口脚本）就连假批次一起走，写 report.json；不给就只走前两样，打印。"""
    t0, hand, wrong = time.time(), by_hand(), faults()
    items = [(f"手算 · {a}", b, c) for a, b, c in hand] + [(f"故意弄错 · {a}", c, b) for a, b, c in wrong] + (whole_batch(run) if run else [])
    passed = all(ok for _, ok, _ in items)
    for a, ok, c in items:
        if run or not ok:
            print("通过  " if ok else "**不通过**", a, f"［{c}］" if c else "")
    print(f"合成检查 {len(items)} 项{'全过' if passed else '没有全过'}：手算 {len(hand)}，故意弄错 {len(wrong)}，假批次 {len(items) - len(hand) - len(wrong)}；{time.time() - t0:.0f} 秒")
    if out is not None:
        run.batch.need_clean()
        run.batch.write_new({Path(out) / "report.json": json.dumps({"passed": passed, "commit": run.batch.head(), "mutants": sum("什么都没弄错" not in a for a, _, _ in wrong), "items": [[a, bool(b), str(c)] for a, b, c in items]}, ensure_ascii=False, indent=1)})
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
