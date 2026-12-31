"""认整个形状（X）的合成检查：不开仿真，不载入看图模型和策略。假世界、写好的策略、假眼睛照 W 的 see_synth.py，另换一个有边沿、会歪的盘子，和会认错、会跟丢的跟踪。四样：
  手算例    对形状的各种情形（平移、歪、只剩一角、混进别的、圈到别的东西上、从头对），重找的钟，六条判据的线，滑、少占显存；W 的手算例也照走一遍
  反例      只露平底中间一小块、真的横挪了：会原地对上、报错位置。事先知道，单独列，不算没过
  故意弄错  W 那一串，加上设计第 8 节第 6 条的每一种：改源码（一次只改一处）、改存下的记录；记下是哪一条抓住的，跑到报错的不算抓住
  假批次    照登记的清单从头走一遍，核对、重放、复算、报表全过，再弄坏几样都要停下
"""
import contextlib
import io
import json
import shutil
import tempfile
import time
from fractions import Fraction
from functools import cache, partial
from multiprocessing import Pool, get_context
from pathlib import Path
from types import SimpleNamespace as Sp

import numpy as np

from cerebel.evaluation import plate_synth as ps
from cerebel.evaluation import see as se
from cerebel.evaluation import see_synth as ss
from cerebel.evaluation import shape_design as xd
from cerebel.evaluation import shape_run as xr
from cerebel.evaluation import shape_stats as xt
from cerebel.perception import place, shape, shape_look
from cerebel.perception import still as sl
from cerebel.perception.place import AWAY, FEW, FRESH

OTHER = Path(__file__).resolve().parents[3] / "scripts/gen2_shape_recount.py"
twisted, poke = ss.twisted, ss.poke
script = cache(ps.script)


# ======================================================================
# 假世界：盘子中间是平的，边沿翘起来，会歪
# ======================================================================
FLAT, WALL, RIM = 0.03, 4.0, 0.07                                   # 平底半径；边沿 z = WALL × (r − 平底半径)²；整个半径


class World(ps.World):
    def dish(self, at, q):
        """盘子：射线和它的头一个交点，一步一步逼近。q：wxyz。→ (画面的哪一块, 沿前方的深度，没有的是无穷)。"""
        R = xt.matrix(np.r_[q[1:], q[0]])
        k = self.near(at, RIM)
        a, b = self.ray[k] @ R, (ps.POSE[0] - at) @ R
        d = -b[2] / a[..., 2]
        for _ in range(12):
            r = np.hypot(b[0] + a[..., 0] * d, b[1] + a[..., 1] * d)
            d = (WALL * np.maximum(r - FLAT, 0) ** 2 - b[2]) / a[..., 2]
        return k, np.where((d > 0) & (np.hypot(b[0] + a[..., 0] * d, b[1] + a[..., 1] * d) <= RIM), d, np.inf)

    def picture(self, flat, eef):
        q = lambda i: flat[10 + 7 * i:13 + 7 * i]
        depth, who = self.table_depth.copy(), np.full(self.table_depth.shape, 8, np.int8)
        for i, (k, d) in ((0, self.dish(q(3), flat[34:38])), (1, self.disc(q(0), 0.04, 0.05)), (7, self.ball(eef + [0, 0, 0.08], 0.05))):
            hit = d < depth[k]
            depth[k][hit], who[k][hit] = d[hit], i
        rgb = np.stack([ps.COLOR[who], (depth * 4000 % 256).astype(np.uint8), (depth * 100 % 256).astype(np.uint8)], -1)
        return rgb, depth.astype(np.float32), who


class Glass(ss.Glass):
    def __init__(self):
        super().__init__()
        self.world = World()


def odd(t):
    """这个编号另有什么特别（W 的那几样照旧）：trick 跟踪从第几张起认错，怎么错；tip 放下以后盘子歪几度。"""
    e = t["episode"]
    trick = {3: ("bowl", 12), 7: ("mix", 14), 11: ("bowl", 103), 13: ("bowl", 44), 15: ("mix", 44)}.get(e % 17)
    return Sp(trick=trick, tip=7.0 if e % 5 == 2 else 0.0)


class Tracker(ps.Tracker):
    """W 的假跟踪，另会认错：bowl 整个圈到碗上，mix 圈里只有五成多是盘子。按名字找到、重新起步，就改回来。"""
    trick = None

    def start(self, box=None, outline=None):
        super().start(box, outline)
        self.n, self.trick = getattr(self, "n", 0), None if getattr(self, "n", 0) else self.trick

    def follow(self, rgb):
        m, score = super().follow(rgb)
        self.n += 1
        if self.trick and self.n > self.trick[1] and score > 0:
            bowl = rgb[..., 0] == ps.COLOR[1]
            if bowl.sum() > 300:
                m = bowl.copy()
                if self.trick[0] == "mix":
                    at = np.flatnonzero((rgb[..., 0] == ps.COLOR[0]).ravel())
                    m.ravel()[at[:int(bowl.sum() * 0.57 / 0.43)]] = True
        return m, score


class Fake(ps.Fake):
    """新的眼睛，不另起进程，一样走管道的格式。"""

    def __init__(self, Eye):
        super().__init__("gdino", space=Sp(Eye=Eye, put=place.put, get=place.get, serve=place.serve), fool=False)
        self.hello |= {"shape": True, "free": False}
        self.eye.tracker = Tracker(self.time)
        self.eye.clock = lambda: 0.6 * self.time[0]                 # 照 W：假的耗时按六成算


GLASS = {}


def eyes(t, how):
    """how：{Eyes, Eye}，弄错的时候换成改过的。旧看图用 V 的假眼睛、W 的类。"""
    glass = GLASS.setdefault("g", None) or Glass()
    GLASS["g"] = glass
    if t["arm"] == xd.SEE:
        link = ps.Fake("gdino", fool=False)
        link.eye.clock = lambda: 0.6 * link.time[0]
        link.eye.tracker = Tracker(link.time)
        out = how.old.Eyes(glass, link)
    else:
        link = Fake(how.Eye)
        out = how.Eyes(glass, link)
    link.eye.tracker.trick = odd(t).trick
    return out


class Ground(ss.Ground):
    """W 的假真跑，另照登记的方向挪盘子，放下以后有的会歪。"""

    def __init__(self, t, eyes=None):
        super().__init__(t, eyes)
        self.odd = ss.odd(t | {"arm": xd.TRUTH} if t["arm"] == xd.FED else t)      # 喂真值的和真值那支，世界要一样
        self.tip, self.told = np.array([0.0, 0.0, 0.0, 1.0]), {"moved": None, "offset": [0.0, 0.0], "tries": []}
        if t["cell"] == xd.MOVED:
            r = np.random.default_rng([3, t["episode"] % 50])
            r.uniform(-0.012, 0.012, 2)
            a = xd.angles(t["episode"])[0]
            v = 0.05 * np.array([np.cos(a), np.sin(a)])
            self.plate = ss.PLATE0 + [*(r.uniform(-0.006, 0.006, 2) + v), 0]
            self.told = {"moved": "plate_1", "offset": v.tolist(), "tries": [{"angle": a, "why": None}]}

    def flat(self):
        f = super().flat()
        f[34:38] = np.r_[self.tip[3], self.tip[:3]]
        return f

    def state(self):
        s = super().state()
        s["obj_quat"][3] = self.tip
        return s

    def step(self, cmd, held, action, fresh):
        if self.down is not None and self.down < self.n:            # 放下以后的下一步起歪着
            a = np.radians(odd(self.t).tip) / 2
            self.tip = np.array([0.0, np.sin(a), 0.0, np.cos(a)])
        return super().step(cmd, held, action, fresh)

    def record(self, moved):
        out, told = super().record(moved)
        told["placed"] = self.told
        if moved:
            out["slide_on"] = np.isin(np.arange(1, self.n + 1), [s for s, _, _ in self.slides])
        return out, told


def build(run=xr, wiring=None, look=shape_look, form=None, old=None):
    """接线的几个模块，弄错的时候换成改过的：run 是 shape_run，wiring 是 W 的 see，look 是眼睛的进程，form 是对形状，old 是 W 的脚印。"""
    if wiring is not None or old is not None:
        run = again(xr)
        run.se = wiring or twisted(se, "from cerebel.perception.still import FITS, KINDS, Clock, Still", "from cerebel.perception.still import FITS, KINDS")
        if old is not None:
            run.se.Clock, run.se.Still = old.Clock, old.Still
    if form is not None:
        look = again(shape_look) if look is shape_look else look
        look.Shape = form.Shape
    return Sp(play=run.play, pack=run.pack, replay=run.replay, Eyes=run.Eyes, Eye=look.Eye, old=run.se)


def again(mod):
    """原样另外载入一份，好换里面的东西，不碰大家在用的那一份。"""
    head = Path(mod.__file__).read_text().split("\n", 1)[0]
    return twisted(mod, head, head)


PLAIN = build()


def one(t, base=xd.OUT, how=PLAIN, meta=None, inside=None):
    """假跑清单里的一项 → (存下的样子, 整张彩色)。base：滑的向量到哪个输出根目录里读。inside：弄错用的，走的时候当成哪一支。"""
    at = xd.located(t, base) | (inside or {})
    env = Ground(at, eyes(at, how) if t["arm"] != xd.TRUTH else None)
    way = how.old if at["arm"] == xd.SEE else how                   # 旧看图整条走 W 的
    arrays, told, rgb = way.pack(way.play(ss.kit(t), at, env, ss.SPEC, ss.CTL, ss.TEXT), env, ss.TEXT)
    told["offset"] = at["vector"] and xr.ag.vector(at["vector"])
    return dict(arrays, meta=json.loads(json.dumps(told | ss.stamp() | t | (meta or {}), ensure_ascii=False))), rgb


item = ss.item
PLAN = {"commit": "假的提交", "ckpt_sha256": "假的模型", "ema": "假的", "free": False}


# ======================================================================
# 手算例
# ======================================================================
@cache
def world():
    return World()


def view(at=(0.0, 0.0, 0.0), deg=0.0, only=None, other=None):
    """盘子挪了 at（毫米）、绕 y 歪了 deg 度的一张 → (圈, 深度)。only(离盘子中心的 x, y，毫米)：只看得见哪一块；other：另混进几成比它高 5 厘米的一块。"""
    w, p, a = world(), ss.PLATE0 + np.array(at) / 1000, np.radians(deg) / 2
    k, d = w.dish(p, np.array([np.cos(a), 0, np.sin(a), 0]))
    ring, depth = np.zeros((512, 512), bool), np.zeros((512, 512), np.float32)
    ring[k], depth[k] = np.isfinite(d), np.where(np.isfinite(d), d, 0)
    if only is not None:
        q = w.lens.pos + w.ray * depth[..., None] - p
        ring &= only(1000 * q[..., 0], 1000 * q[..., 1])
    if other:
        n = int(ring.sum() * other / (1 - other))
        free = np.argwhere(~ring[:150, :150])[:n]
        ring[free[:, 0], free[:, 1]], depth[free[:, 0], free[:, 1]] = True, 1.0
    return ring, depth


def seen(*views, lens=None):
    """连着看几张 → [(状态, 位置比第 0 张挪了几毫米, 那一行)]。views：(圈, 深度, 看得见八成没有)。"""
    s, out = shape.Shape(lens or world().lens), []
    for n, (ring, depth, wide) in enumerate(views):
        got = s.look(n, FRESH, ring, depth, wide)
        out.append((got["kind"], 1000 * (s.pos - s.model.home), got))
    return out


def counter():
    """反例：只露平底中间一小块，真的横挪了 8 毫米 → (状态, 报的挪了几毫米, 真挪了几毫米)。"""
    kind, at, _ = seen((*view(), True), (*view((8, 0, 0), only=lambda x, y: np.hypot(x, y) < 20), False))[1]
    return kind, float(np.hypot(*at[:2])), 8.0


class Spoken:
    """照写好的一串报圈：第 n 张用第几个样子；重新起步记下来。"""

    def __init__(self, looks, order):
        self.looks, self.order, self.n, self.starts = looks, order, 0, []

    def start(self, box=None, outline=None):
        self.starts.append(self.n)

    def follow(self, rgb):
        m = self.looks[self.order(self.n)][0]
        self.n += 1
        return m, 5.0


def clocked(order, found, frames=26, big=None):
    """眼睛的规矩单独走：order(第几张) → 0 整个盘子、1 圈到别的东西上；found(第几张) 找不找得到。→ (每一张的行, 跟踪, 眼睛)。"""
    looks = [view(), view((0, 0, 50), only=lambda x, y: np.hypot(x, y) < 45)]
    t = Spoken(looks, order)
    e = shape_look.Eye(t, lambda rgb, names, target: ([0, 0, 1, 1], 0.9, []) if found(t.n) else (None, float("nan"), []))
    e.begin(ps.pd.NAMES, ps.pd.TARGET, world().lens)
    rows = [e.see(np.zeros((512, 512, 3), np.uint8), looks[order(n)][1])[0] for n in range(frames)]
    return rows, t, e


def by_hand():
    """→ [(项, 对不对, 说明)]。每一个数都是先手算好写在这里的。"""
    out = []
    add = lambda name, ok, text="": out.append((name, bool(ok), str(text)))
    near = lambda a, b, tol: np.abs(np.asarray(a) - b).max() < tol
    whole = (*view(), True)
    # 对形状
    a = seen(whole, (*view((4, -3, 1)), True), (*view((9, -8, 1)), True))
    add("平移：每张挪几毫米，都对上，位置差不到 0.2 毫米，没有从头对过", all(k == 0 and near(p, w, 0.2) and not g["again"] for (k, p, g), w in zip(a, ((0, 0, 0), (4, -3, 1), (9, -8, 1)))), [np.round(p, 2).tolist() for _, p, _ in a])
    k, p, g = seen(whole, (*view((3, 2, 0), 6), True))[1]
    lean = xt.between(np.array(g["turn"])[:, 2], xt.UP)
    o = view_center()                                               # 参照点不在盘子原点上：歪了以后它自己也动，R(o − c) + c + 平移 − o
    want = xt.matrix([0, np.sin(np.radians(3)), 0, np.cos(np.radians(3))]) @ o - o + [3, 2, 0]
    add("歪：歪 6 度又挪了，对上，转角差不到 0.2 度，位置差不到 0.3 毫米", k == 0 and abs(lean - 6) < 0.2 and near(p, want, 0.3), (round(lean, 2), np.round(p - want, 2).tolist()))
    k, p, g = seen(whole, (*view((5, -4, 0), only=lambda x, y: x < -25), False))[1]
    add("只剩一角：看得见两三成，挪了 6 毫米，对上，位置差不到 0.5 毫米", k == 0 and near(p, (5, -4, 0), 0.5) and g["used"] <= 800, (np.round(p, 2).tolist(), g["used"]))
    mixed = view((4, 3, 0), other=0.3)
    mine = place.shrink(mixed[0]) & view((4, 3, 0))[0]              # 收过以后还是盘子的占几成
    k, p, g = seen(whole, (*mixed, True))[1]
    add("圈里三成是别的东西：对得上的正好是剩下那些盘子上的，还算对上，位置差不到 0.3 毫米", k == 0 and abs(g["fit"] - mine.sum() / place.shrink(mixed[0]).sum()) < 0.02 and near(p, (4, 3, 0), 0.3), (round(g["fit"], 3), np.round(p, 2).tolist()))
    k, p, g = seen(whole, (*view((4, 3, 0), other=0.5), True))[1]
    add("圈里五成是别的：不到六成，没对上，位置留着上一次的；这一张自己试出来的照存", k == 4 and near(p, (0, 0, 0), 1e-9) and g["fit"] < 0.6 and np.isfinite(g["move"]).all(), round(g["fit"], 3))
    k, p, g = seen(whole, (*view((0, 0, 60), only=lambda x, y: np.hypot(x, y) < 45), False))[1]
    add("整个圈到高 6 厘米的别的东西上：没对上，不许从头对", k == 4 and near(p, (0, 0, 0), 1e-9) and not g["again"] and g["rounds"][1] == 0, g["fit"])
    hop = (-150, 60, 0)                                             # 比盘子还宽：和原来的地方一点都不重
    far = seen(whole, (*view(hop), True), (*view((-148, 60, 0)), True))
    add("一下挪了 16 厘米、看得全：从上一次的起对不上，从头对过，对上了；下一张从新的地方起，不用再从头", far[1][0] == 0 and far[1][2]["again"] and near(far[1][1], hop, 0.3) and far[1][2]["both"][0] < 0.6 <= far[1][2]["both"][1] and far[2][0] == 0 and not far[2][2]["again"], (far[1][2]["both"], np.round(far[1][1], 2).tolist()))
    k, p, g = seen(whole, (*view(hop), False))[1]
    add("同样一下挪了 16 厘米，看得见不到八成：不许从头对，没对上，位置不动", k == 4 and not g["again"] and np.isnan(g["both"][1]) and near(p, (0, 0, 0), 1e-9), g["both"])
    s = shape.Shape(world().lens)
    s.look(0, FRESH, *whole)
    told = iter([(np.array([1.0, 0, 0]), np.eye(3), 0.5, 3), (np.array([2.0, 0, 0]), np.eye(3), 0.5, 4), (np.array([1.0, 0, 0]), np.eye(3), 0.5, 3), (np.array([2.0, 0, 0]), np.eye(3), 0.501, 4)])
    s.model.fit = lambda q, t, R: next(told)
    x, y = s.look(1, FRESH, *whole), s.look(2, FRESH, *whole)
    add("两次一样多，留前一次的；后一次多一点点，用后一次的", x["move"] == [1, 0, 0] and y["move"] == [2, 0, 0] and x["rounds"] == [3, 4] and x["both"] == [0.5, 0.5] and x["kind"] == y["kind"] == 4, (x["move"], y["move"]))
    s.model.fit = lambda q, t, R: (np.array([1.0, 0, 0]), np.eye(3), share, 1)
    kinds = []
    for share in (0.6, float(np.nextafter(0.6, 0))):
        kinds.append(s.look(3, FRESH, *view(), False)["kind"])
    add("正好六成算对上，差一点点不算", kinds == [0, 4], kinds)
    s = shape.Shape(world().lens)
    x = [s.look(0, FEW, *whole)["kind"], s.look(1, FRESH, *whole)["kind"]]
    add("第 0 张点太少：没有模板，以后看得再全也不算对上，位置是空的", x == [FEW, 4] and np.isnan(s.pos).all() and s.model is None, x)
    q = s.look(2, AWAY, *whole)
    add("没对过的那几张：几成、平移是空值，取 0 个点、0 轮", q["kind"] == AWAY and np.isnan(q["fit"]) and q["used"] == 0 and q["rounds"] == [0, 0])
    thin = [seen(whole, (*view(only=lambda x, y: np.abs(x) < w), False))[1][2]["used"] for w in (90, 8)]
    n = [int(place.shrink(view(only=lambda x, y: np.abs(x) < w)[0]).sum()) for w in (90, 8)]
    add("取点：每隔 ⌈点数 ÷ 800⌉ 个取一个", thin == [-(-v // -(-v // 800)) for v in n] and max(thin) <= 800, (n, thin))
    # 重找的钟
    r, t, e = clocked(lambda n: 0 if n == 0 else 1, lambda n: n == 0, 32)
    add("第 0 张对上、第 1 张起都没对上：第 10、20、30 张找；没找到框的也算找过，跟踪没有换", [v["n"] for v in r if v["looked"]] == [0, 10, 20, 30] and t.starts == [0] and {v["of"] for v in r} == {0}, [v["n"] for v in r if v["looked"]])
    model = None
    r, t, e = clocked(lambda n: 1 if 3 <= n < 14 else 0, lambda n: True)
    model = e.shape.model
    add("第 3～13 张没对上：第 12 张找、找到，换新的跟踪；第 14 张又对上；模板还是第 0 张的，见过最大的没有清", [v["n"] for v in r if v["looked"]] == [0, 12] and t.starts == [0, 12] and [v["why"] for v in r[11:16]] == [4, 4, 4, 0, 0] and np.array_equal(model.home, np.array(r[0]["spot"])) and r[-1]["big_of"] == 0 and r[13]["of"] == 2, [v["why"] for v in r])
    # W 的钟、手上的数、规则乙、停住、说对的分类：代码没有动，手算例照走一遍
    old = ss.by_hand()
    add(f"W 的手算例 {len(old)} 例照走一遍（手上的数、钟、规则乙、不在了、第 300 步、说对的分类、碰倒）", all(ok for _, ok, _ in old), [a for a, ok, _ in old if not ok])
    # 第三条：哪些张、超过几毫米、连着几张
    num = xt.rules()

    def eye_row(T, c, off, kind):
        """拿起来在 c、停在 T；off(n) 第 n 张差几毫米，kind(n) 什么状态。"""
        n = T + 1
        O = np.zeros((n, 4, 3))
        rec = {"meta": {"event": {"kind": "没报", "step": T}, "changed": c, "last": {"memory": 0}}, "judge": np.zeros((T, 4), bool), "state_obj_pos": O, "state_obj_quat": np.tile([0.0, 0, 0, 1], (n, 4, 1)), "rule_count": np.zeros(n, int), "eye_n": np.arange(n), "hand_k": np.arange(n), "hand_of": np.arange(n), "hand_kind": np.zeros(n, int), "hand_plate": np.zeros((n, 3)), "eye_plate": np.zeros((n, 3)), "eye_of": np.arange(n),
               "eye_pos": np.array([[off(i) / 1000, 0, 0] for i in range(n)]), "eye_kind": np.array([kind(i) for i in range(n)]), "eye_looked": np.zeros(n, bool), "eye_found": np.zeros(n, bool), "eye_again": np.zeros(n, bool), "eye_rounds": np.zeros((n, 2), int), "eye_turn": np.tile(np.eye(3), (n, 1, 1)), "eye_area": np.ones(n), "eye_big": np.ones(n)}
        b = xt.brief(rec, {"batch": "main", "cell": "here", "arm": "shape", "episode": 400}, num)
        return b["span"], b["fits"], b["over"], b["row"], b["lost"]
    cases = [eye_row(30, 10, lambda n: 11 if n <= 10 else 1, lambda n: 0), eye_row(30, 10, lambda n: 11 if 11 <= n <= 14 or 16 <= n <= 19 else 9.99, lambda n: 0), eye_row(30, 10, lambda n: 11 if 11 <= n <= 19 else 0, lambda n: 4 if n in (15, 25, 26) else 0), eye_row(30, 10, lambda n: 11 if n >= 26 else 0, lambda n: 0), eye_row(30, 30, lambda n: 99, lambda n: 0)]
    add("第三条数哪些：第 10 步拿起来，第 11～30 张；拿起来那张不算；中间隔一张没对上就断；正好拿到停下为止；拿起来就停的没有张", cases == [(20, 20, 0, 0, [0, None]), (20, 20, 8, 4, [0, None]), (20, 17, 8, 4, [2, 25]), (20, 20, 5, 5, [0, None]), (0, 0, 0, 0, [0, None])], cases)
    add("最长的一段：一样长取在前的；几局一样长取格的次序、编号在前的", xt.longest([1, 1, 0, 1, 1]) == (2, 0) and xt.farthest([{"cell": c, "episode": e, "lost": [n, 9]} for c, e, n in (("slide", 400, 3), ("moved", 410, 3), ("moved", 405, 3), ("here", 400, 2))]) == ["moved", 405, 3, 9] and xt.farthest([{"cell": "here", "episode": 400, "lost": [0, None]}]) is None)
    # 判据的线
    F = lambda lo, hi=0: {"lo": Fraction(lo), "hi": Fraction(hi)}
    base, tiny = {"一": F(-4), "二": F(-4), "四": F(-4), "五": F(0, 1)}, Fraction(1, 10 ** 9)
    V = lambda said=(590, 570), third=(50_000, 0, 0), gone=(0, 38), **kw: xt.verdict(base | kw, said, third, gone, num)
    every = "一二三四五六"
    lines = [(V(), every), (V(一=F(-5)), "二三四五六"), (V(一=F(-5 + tiny)), every), (V(二=F(-5)), "一三四五六"), (V(二=F(-5 + tiny)), every), (V(said=(0, 0)), "一三四五六"), (V(said=(600, 570)), every), (V(said=(600, 569)), "一三四五六"), (V(said=(560, 540)), every), (V(said=(560, 539)), "一三四五六"),
             (V(third=(1000, 1, 1)), every), (V(third=(999, 1, 1)), "一二四五六"), (V(third=(50_000, 4, 4)), every), (V(third=(50_000, 5, 5)), "一二四五六"), (V(third=(0, 0, 0)), "一二四五六"), (V(四=F(-5)), "一二三五六"), (V(四=F(-5 + tiny)), every), (V(五=F(0, 2)), "一二三四六"), (V(五=F(0, 2 - tiny)), every), (V(gone=(1, 39)), "一二三四五"), (V(gone=(0, 37)), "一二三四五")]
    add("六条的线：端点碰线不过，差一点点就过；95%、540、0.1% 含等号，连着 4 张过、5 张不过，一次没报、一张都没对上不过；半路没了 0 局、38 局", all("".join(k for k in every if v[k]) == w and v["都过"] == (w == every) for v, w in lines), f"{len(lines)} 例")
    pick = xt.picks()
    g = [(s, int(s == 0)) for s in range(50) for _ in range(4)]
    c, hits = xt.contrast([g], pick), np.sort((pick == 0).sum(1))
    want = [2 * (Fraction(int(hits[i])) + f * int(hits[i + 1] - hits[i])) for i, f in ((249, Fraction(39, 40)), (9749, Fraction(1, 40)))]
    add("区间：种子 20280302；只有一个起点有差，端点就是它被抽到的次数的分位数 × 2 个百分点", (c["diff"], c["lo"], c["hi"]) == (2, *want) and np.array_equal(pick, np.random.default_rng(20280302).integers(0, 50, (10000, 50))), (str(c["lo"]), str(c["hi"])))
    # 少占显存
    rings, scores = np.arange(12, dtype=np.uint8).reshape(3, 4), np.array([1.0, np.nan, 2.0])
    p = lambda found=(0, 2), s=scores, r=rings: [{"rings": r, "scores": s, "found": list(found)}, {"rings": r, "scores": s, "found": [0]}]
    use = lambda b, c: run_script().alike({"原来的一": p(), "原来的二": b, "放掉的": c})[0]
    add("少占显存：三遍逐位相同、都重找到过才许用；分数差一个末位、圈差一个像素、原来的两遍自己不同、有一遍没找到，都不许", [use(p(), p()), use(p(), p(s=np.array([1.0, np.nan, np.nextafter(2.0, 3)]))), use(p(), p(r=rings ^ np.eye(3, 4, dtype=np.uint8))), use(p(s=scores + 1), p()), use(p(), p(found=(0,)))] == [True, False, False, False, False])
    # 滑
    N, piece = 60, np.array([0.01, -0.02])

    def slide(L, let, n=N, vec=piece, wrong=lambda r: None):
        g, z = np.ones(n), np.where(np.arange(n + 1) >= L, 0.05, 0.0)
        if let:
            g[let - 1:] = -1.0
        steps = [s for s in range(L + 1, L + 11) if s <= n and (not let or s <= let)]
        O = np.zeros((n + 1, 4, 3))
        O[:, 0, 2] = z
        flat = np.zeros((n + 1, 79))
        for s in range(1, n + 1):
            flat[s] = flat[s - 1]
            if s in steps:
                flat[s, 31:33] += vec / 10
        rec = {"action_cmd": np.c_[np.zeros((n, 6)), g], "state_obj_pos": O, "state_gripper_qpos": np.tile([0.01, -0.01], (n + 1, 1)), "flat": flat, "slide_step": np.array(steps, np.int16), "slide_on": np.isin(np.arange(1, n + 1), steps), "slide_before": flat[[s - 1 for s in steps]], "slide_after": flat[steps], "meta": {"slid": {"piece": [*(vec / 10), 0.0], "lift": L, "pieces": len(steps)}, "offset": vec.tolist()}}
        wrong(rec)
        return xt.slid_right(rec, {}, piece.tolist())
    got = [slide(20, None), slide(20, 25), slide(20, 21), slide(55, None)]
    add("滑：第 20 步拿起来滑 21～30；第 25 步张爪，那一步还滑，共 5 段；第 21 步就张爪，1 段；第 55 步才拿起来，走完第 60 步只滑 5 段", got == [([], 10), ([], 5), ([], 1), ([], 5)], got)
    bad = [slide(20, None, vec=piece * 2)[0], slide(20, None, wrong=lambda r: r["slide_step"].__setitem__(0, 20))[0], slide(20, None, wrong=lambda r: r["slide_after"].__setitem__((3, 31), 1.0))[0]]
    add("滑：向量不是登记的、步号差一步、有一段位移不对，都报", all(bad), [b[:1] for b in bad])
    return out


@cache
def view_center():
    """第 0 张各点的平均，离盘子原点（毫米）。"""
    m, d = view()
    return 1000 * (world().lens.points(place.shrink(m), d).mean(0) - ss.PLATE0)


def run_script():
    return script(OTHER.with_name("gen2_shape.py"))


# ======================================================================
# 故意弄错
# ======================================================================
def replays(rec, t, how=PLAIN, raw_rule=False):
    return ss.replay_differs(rec, how.replay(ss.kit(t), rec, t, ss.SPEC, ss.CTL, raw_rule=raw_rule))


def inspect_(rec, t, base, old=None, truth=None, replayed=True, how=PLAIN):
    """一份记录照正式的核法核 → 哪几条不过。"""
    x, num, other = item(t), xt.rules(), script(OTHER)
    bad = {"齐全"} if xt.sourced(rec, x, PLAN) else set()
    hit = lambda name, got: bad.add(name) if got else None
    if t["batch"] != xd.NONE:
        hit("摆法", xt.placed_right(rec, x))
    if t["cell"] == xd.SLIDE:
        hit("滑", xt.slid_right(rec, x, xr.ag.vector(xd.located(t, base)["vector"]))[0])
    if old is not None:
        hit("老编号", xt.as_same(rec, old))
    if truth is not None:
        hit("喂真值", xt.st.as_twin(rec, truth))
    if "given" in rec:
        hit("收到的", xt.received(rec, x, num.w, se.sd.Q)[0])
        hit("接触", xt.st.touched(rec)[0])
    if t["arm"] != xd.TRUTH:
        hit("送过什么", xt.told_right(rec, x))
    if t["arm"] == xd.SHAPE:
        hit("新的眼睛", xt.by_eye(rec, x)[0])
    if t["arm"] == xd.SEE:
        hit("旧的眼睛", xt.old_eye(rec, x))
    if t["batch"] == xd.GONE:
        hit("藏", xt.st.hidden(rec, x, num))
    if replayed and t["arm"] == xd.SHAPE and "given" in rec:
        hit("重放", replays(rec, t, how)[0])
    with tempfile.TemporaryDirectory() as tmp:                      # 复算那份读文件：存一份给它
        p = Path(tmp) / x["path"]
        p.parent.mkdir(parents=True)
        np.savez(p, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(rec["meta"])))
        got = other.job((tmp, (x["batch"], x["cell"], x["arm"], x["episode"])))
    return bad | ({f"复算（{'、'.join(got['bad'][:2])[:24]}）"} if got["bad"] else set())


TODO = []                                                           # 故意弄错的那几种：(弄错了什么, 怎么走, 该由哪一条抓住)；分进程的时候照编号取


def tried(i):
    what, f, want = TODO[i]
    try:
        got = f()
    except Exception as e:                                          # 跑到报错的不算抓住
        return what, f"报错了，不算：{type(e).__name__} {e}"[:160], False
    return what, "、".join(sorted(got)) or "没有响", any(g.startswith(want) for g in got) if want else not got


def faults(n_jobs=14):
    """→ [(弄错了什么, 抓住它的几条, 抓住没有)]。先拿没弄错的走一遍，一条都不许响。"""
    TODO.clear()
    T = lambda c, w, e, b=xd.MAIN: xd.task(b, c, w, e)
    add = lambda what, f, want: TODO.append((what, f, want))
    with tempfile.TemporaryDirectory() as base:
        many = range(400, 440)
        for e in many:                                              # 滑的向量从同编号的开局就挪·真值读：先备好登记的那一项
            p = Path(base) / f"main/steps/moved_truth_ep{e:03d}.npz"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez(p, meta=np.array(json.dumps({"placed": Ground(T(xd.MOVED, xd.TRUTH, e)).told})))
        go = lambda t, how=PLAIN, **kw: one(t, base, how, **kw)[0]
        look = lambda rec, t, **kw: inspect_(rec, t, base, **kw)
        A, S, G, D = T(xd.HERE, xd.SHAPE, 401), T(xd.SLIDE, xd.SHAPE, 402), T(xd.HERE, xd.SHAPE, 402, xd.GONE), T(xd.SLIDE, xd.SEE, 402)
        L = T(xd.HERE, xd.SHAPE, 411)                               # 411 % 17 = 3：第 12 张起圈到碗上，十张以后找回来
        M = T(xd.HERE, xd.SHAPE, 415)                               # 415 % 17 = 7：第 14 张起圈里只有五成五是盘子
        K = T(xd.HERE, xd.SHAPE, 436)                               # 436 % 17 = 11：第 103 张起圈到碗上，正好在要报的时候
        B, P = T(xd.SLIDE, xd.SHAPE, 404), T(xd.SLIDE, xd.SHAPE, 406)      # 盘子在滑的时候圈错：% 17 = 13 圈到碗上，= 15 圈里只有五成多是盘子
        V = T(xd.SLIDE, xd.SEE, 405)                                # 旧看图：满 12 步那一刻正好在按名字找，没有新的到
        C, O = T(xd.MOVED, xd.TRUTH, 403), T(xd.MOVED, xd.TRUTH, 203, xd.OLD)
        for t in (A, S, G, D, L, M, K, B, P, V, C, T(xd.SLIDE, xd.TRUTH, 402), T(xd.HERE, xd.SHAPE, 400, xd.NONE), T(xd.MOVED, xd.SHAPE, 420), T(xd.SLIDE, xd.SHAPE, 423), T(xd.SLIDE, xd.SEE, 411)):
            add(f"什么都没弄错（{t['batch']} {t['cell']} {t['arm']} {t['episode']}）：一条都不许响", lambda t=t: look(go(t), t), None)
        add("什么都没弄错（老编号和 W 的）：一条都不许响", lambda: look(go(O), O, old=go(O)), None)

        def pair(how=PLAIN):
            t = T(xd.MOVED, xd.FED, 403, xd.CHECK)
            return look(go(t, how), t, truth=go(C))
        add("什么都没弄错（喂真值的和真值那支）：一条都不许响", pair, None)
        wire = lambda *p: lambda: {"wiring": twisted(se, *p)}       # 晚一点才改源码：在用到的那个进程里改
        form = lambda *p: lambda: {"form": twisted(shape, *p)}
        eye = lambda *p: lambda: {"look": twisted(shape_look, *p)}

        def wrong(what, t, how, want):
            def f():
                bad = build(**how())
                return look(go(t, bad), t, how=bad)
            add(what, f, want)
        # 设计第 8 节第 6 条
        wrong("模板用了第 1 张", A, form("        if n == 0:\n", "        if n <= 1:\n"), "复算")
        wrong("从头对没有看八成", L, form("bool(first < ENOUGH and wide)", "bool(first < ENOUGH)"), "复算")
        wrong("六成写成五成", M, form("ENOUGH, HIT, NEAR = 0.6,", "ENOUGH, HIT, NEAR = 0.5,"), "复算")
        wrong("没对上也改了位置", P, lambda: form("        if kind == FIT:\n", "        if True:\n")() | eye("        if kind == FIT:\n            note.fresh, note.pos = n, self.shape.pos\n", "        note.pos = self.shape.pos\n        if kind == FIT:\n            note.fresh = n\n")(), "复算")
        wrong("没对上也报", K, wire("in (FRESH, FITS))", "in (FRESH, FITS, 4))"), "复算")
        wrong("重找的钟还是照面积", A, eye("        if kind == FIT:\n            note.fresh, note.pos = n, self.shape.pos", "        if kind == FIT:\n            note.pos = self.shape.pos\n        if why == 0:\n            note.fresh = n"), "复算")
        wrong("找到以后重做了模板", B, eye("                self.live = True\n        mask", "                self.live = True\n                if n:\n                    self.shape.model = None\n                    self.shape.look(0, 0, rgb[..., 0] == 200, depth, True)\n        mask"), "复算")
        add("旧看图用了新规矩", lambda: look(go(D, inside={"arm": xd.SHAPE}), D), "旧的眼睛")
        # 另加几种对形状的
        wrong("位置取了这一张的平均", A, form("self.model.home + t / 1000", "points.mean(0)"), "复算")
        wrong("只会平移", T(xd.HERE, xd.SHAPE, 402), form("            R = R @ rotation(turn).T\n", ""), "复算")
        wrong("每一张都从头对", A, form("self.model.fit(q, self.t, self.R)", "self.model.fit(q, q.mean(0), np.eye(3))"), "复算")
        wrong("圈没有收 1 像素", A, form("        m = shrink(ring)\n", "        m = ring\n"), "复算")
        # W 第 8 节第 9 条的那一串，走新看图
        wrong("高度没对齐", A, wire("sd.Z + (p[2] - first[2])", "p[2]"), "收到的")
        wrong("拿真值当眼睛的", A, wire("out[\"obj_pos\"][self.row], out[\"obj_quat\"][self.row] = self.plate(), sd.Q", "pass"), "新的眼睛")
        wrong("早到一步", A, wire('self.reports[self.k + 1]["a"] <= n', 'self.reports[self.k + 1]["a"] <= n + 1'), "复算")
        wrong("晚到一步", A, wire('self.reports[self.k + 1]["a"] <= n', 'self.reports[self.k + 1]["a"] < n'), "复算")
        wrong("没有新的到也报", V, wire("return (True, True) if not self.by_eye else (self.new > 0,", "return (True, True) if not self.by_eye else (True,"), "复算")
        wrong("旧的当刚对上的", L, lambda: {"run": twisted(xr, '"of": row["of"], "kind": row["why"], "a": a}', '"of": n, "kind": 0, "a": a}')}, "复算")
        wrong("谓词漏进规则乙", A, wire("*feed.fresh), name_emb", "*feed.fresh) or hasattr(env, \"judge\") and env.judge.rows[-1][0], name_emb"), "复算")
        add("报完没停", lambda: look(ss.cut(go(A)), A), "齐全")
        wrong("停的时候张了爪", A, wire("gripper=0.0)", "gripper=-1.0)"), "复算")
        wrong("拿起来以前就按没了停", T(xd.HERE, xd.SHAPE, 400), wire("for m in range(self.k, -1 if changed is None else changed, -1):\n            if self.reports[m][\"kind\"] != AWAY:\n                break\n            n += 1\n        return n if changed is not None else 0", "return 10 * (self.k > 12)"), "复算")
        add("编号错位", lambda: look(go(T(xd.HERE, xd.SHAPE, 402), meta={"file": A["file"]}), A), "齐全")
        add("读错了对照", lambda: look(go(O), O, old=go(T(xd.HERE, xd.TRUTH, 203, xd.OLD))), "老编号")
        wrong("规则乙读了换以前的状态", A, wire('rule.push(raw["state"] if raw_rule else inner.state', 'rule.push(raw["state"]'), "重放")
        wrong("喂真值的其实喂了看到的", T(xd.MOVED, xd.FED, 403, xd.CHECK), wire('t["arm"] in sd.BY_EYE\n', 't["arm"] in sd.EYED\n'), "收到的")
        wrong("旧看图的脚印用了上一帧的", T(xd.SLIDE, xd.SEE, 412), lambda: {"old": twisted(sl, "        if why == FRESH:\n            self.last", "        if why in (FRESH, HIDDEN):\n            self.last")}, "复算")
        # 改记录
        flip = lambda k, i, v: (lambda r: r[k].__setitem__(i, v))
        for what, t, f, want in (("实发的命令差 1e-6", A, lambda r: r["action_cmd"].__setitem__((20, 0), r["action_cmd"][20, 0] + 1e-6), "复算"), ("到手步改了一张", A, flip("eye_a", 9, 11), "复算"), ("状态改了一张", A, lambda r: (r["eye_kind"].__setitem__(9, 4), r["eye_why"].__setitem__(9, 4), r["eye_fresh"].__setitem__(9, False)), "复算"), ("圈少了一个字节", A, lambda r: r["eye_ring"].__setitem__((3, int(np.flatnonzero(r["eye_ring"][3])[90])), 0), "复算"), ("位置差了 0.002 毫米", A, lambda r: r["eye_pos"].__setitem__((9, 0), r["eye_pos"][9, 0] + 2e-6), "复算"), ("从头对过没有改了一张", A, flip("eye_again", 9, True), "复算"),
                                 ("写成了相容", A, lambda r: r["eye_kind"].__setitem__(9, 5), "新的眼睛"), ("报的时候写的是新鲜", A, lambda r: r["meta"]["event"].update(state="新鲜"), "新的眼睛"), ("裁判的手掌改了一步", A, flip("judge", (40, 3), True), "接触"), ("老编号的盘子差一个末位", O, lambda r: r["flat"].__setitem__((9, 31), np.nextafter(r["flat"][9, 31], 9)), "老编号"), ("眼睛的进程里有 MuJoCo", A, lambda r: r["meta"]["last"].update(barred=["mujoco"]), "送过什么"), ("另送了真盘子给眼睛", A, lambda r: r["meta"]["sent"].update({"see depth plate rgb": 1}), "送过什么"), ("旧图放掉了，和定下来的不一样", A, lambda r: r["meta"]["eye"].update(free=True), "齐全"), ("提交不对", A, lambda r: r["meta"].update(git_commit="别的"), "齐全"),
                                 ("藏晚了一步", G, lambda r: r["slide_step"].__setitem__(0, r["slide_step"][0] + 1), "藏"), ("藏了以后画面里还有", G, flip("eye_truth", (-1, 0), 1), "藏"), ("镜像的设施摆错了", A, flip("mirror_pos", (0, 0), 9.0), "齐全"), ("滑的向量不是那一局的", S, lambda r: r["meta"]["slid"]["piece"].__setitem__(0, 0.0), "滑"), ("旧看图那支滑的向量不是那一局的", D, lambda r: r["meta"]["offset"].__setitem__(0, 0.0), "滑"), ("少滑了一段", S, lambda r: r.update(slide_step=r["slide_step"][:-1]), "滑"), ("开局挪的方向取了下一行", C, lambda r: r["meta"]["placed"]["tries"][0].update(angle=xd.angles(404)[0]), "摆法")):
            add(f"改记录：{what}", lambda t=t, f=f: look(poke(go(t), f), t, old=go(t) if t["batch"] == xd.OLD else None, replayed=False), want)
        add("重放抓得住：故意让规则乙读原状态里的盘子（乱码）", lambda: {"重放"} if replays(go(A), A, raw_rule=True)[1] else set(), "重放")
        with get_context("fork").Pool(n_jobs) as pool:
            return pool.map(tried, range(len(TODO)), chunksize=1)


# ======================================================================
# 假批次：照登记的清单从头走
# ======================================================================
def fake_one(base, commit, old_root, t):
    rec, rgb = one(t, base, meta=ss.stamp(commit))
    p = Path(base) / xd.path(t)
    ss.save(p, rec)
    if rgb is not None:
        (p.parent.parent / "full").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p.parent.parent / "full" / p.name, rgb=rgb)
    if t["batch"] == xd.OLD:
        ss.save(Path(old_root) / p.name, rec)
    return len(rec["flat"])


def whole_batch(run, n_jobs=14):
    """run：入口脚本那个模块。→ [(项, 过没有, 说明)]。"""
    names = ("BASE", "sealed", "golden_same", "weights", "before_run", "redrawn", "replayed", "old_path")
    keep, out, clean, commit = {k: getattr(run, k) for k in names}, [], run.batch.need_clean, "假" * 40
    with tempfile.TemporaryDirectory() as tmp:
        base, old = Path(tmp) / "shape", Path(tmp) / "old"
        try:
            run.BASE, run.sealed, run.golden_same, run.weights, run.before_run, run.batch.need_clean = base, lambda: ([], 5449), lambda: (True, "假的"), lambda: [], lambda *a, **k: [], lambda: None
            run.redrawn, run.old_path = lambda: ("假的重画", True, "假的"), lambda p: str(old / Path(p).name) if str(p).startswith(xt.W) else p
            run.replayed = lambda: run.replay_item([(xd.path(t), *both_ways(base, t)) for t in run.thirty()[::3]] * 3)
            t0 = time.time()
            for b in xd.BATCHES:
                (base / b).mkdir(parents=True)
                (base / b / "plan.json").write_text(json.dumps({"batch": b, "commit": commit, "ckpt_sha256": "假的模型", "ema": "假的", "free": False, "tasks": xd.tasks(b)}))
                (base / b / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 1, "group": "shape", "card before": [], "card most": 0}) + "\n")
            (base / "logs").mkdir()
            (base / "logs/memory.json").write_text(json.dumps({"use": False, "commit": commit, "items": [["假的", True, ""]], "MB": {"原来的一": [{"开头": 1, "最多": 2}]}}))
            steps = []
            with Pool(n_jobs) as pool:                              # 开局就挪的真值先跑：滑的向量从它读
                for jobs in (xd.part("moved")[1], [t for p in xd.PARTS if p != "moved" for t in xd.part(p)[1]]):
                    steps += pool.map(partial(fake_one, base, commit, old), jobs, chunksize=2)
            (base / "synth").mkdir()
            (base / "synth/report.json").write_text(json.dumps({"passed": True, "commit": commit, "items": [], "mutants": 0, "counter": "假的"}))
            said = io.StringIO()

            def quiet(f):
                said.seek(0)
                said.truncate()
                with contextlib.redirect_stdout(said):
                    return f()
            lines = lambda: [x for x in said.getvalue().splitlines() if "**不通过**" in x or x.startswith("- ")]
            for path in base.glob("time/steps/*.npz"):              # 估快慢要读的秒数
                ss.save(path, poke(xt.load(path), lambda r: r["meta"].update(seconds=5.0)))
            for name, f in (("老编号、计时先核", run.gate_old), ("喂真值、真值先核", run.gate_fed)):
                ok = quiet(lambda f=f: f(n_jobs))
                out.append((f"假批次：{name}，过了", ok, "；".join(lines()[:3]) or "全过"))
            ok = quiet(lambda: run.verify(n_jobs))
            R = json.loads((base / "report/report.json").read_text())["R"] if ok else {}
            out.append((f"假批次：照登记的清单 {len(steps):,} 局、{sum(steps):,} 帧从头走完，核对全过，出了报表", ok, f"{time.time() - t0:.0f} 秒；{R.get('判')}" if ok else "；".join(lines()[:5])))
            if ok:
                A, S = R["各支"], R["三格新看图"]
                kinds = {k for v in A.values() for k, n in v["没说对"].items() if n}
                out.append(("假批次里各种情形都有：没说对的几类；对上了、没对上，重找、找到、找回来就对上，从头对过；碰倒", kinds >= {"没放成", "没报", "报早了", "停住以后又不成立了", "手还碰着"} and S["看清"]["没对上"] > 0 and S["按名字重找"][1] > 0 and S["找回来的当张对上了"] > 0 and S["从头对过"] > 0 and S["看清"]["超过 10 毫米"] >= 0 and sum(v["碰倒别的"] for v in A.values()) > 0, f"{'、'.join(sorted(kinds))}；{ {k: S['看清'][k] for k in ('张', '对上了', '没对上', '最长连着没对上')} }，重找 {S['按名字重找']}，从头 {S['从头对过']}"))
                shutil.move(base / "report", base / "kept")

            def broken(what, do, undo, want):
                do()
                try:
                    passed = quiet(lambda: run.verify(n_jobs))
                    hit = [x for x in said.getvalue().splitlines() if "**不通过**" in x]
                    out.append((f"弄坏假批次：{what} → 停，不写报表", not passed and any(want in h for h in hit) and not (base / "report").exists(), "；".join(h.split("|")[1].strip()[:34] for h in hit)))
                finally:
                    undo()
            at = lambda n: base / f"main/steps/{n}.npz"
            a, b, c, d, away = at("moved_shape_ep433"), at("here_shape_ep440"), at("here_shape_ep441"), at("here_shape_ep450"), base / "away.npz"
            if ok:
                broken("少一局", lambda: a.rename(away), lambda: away.rename(a), "齐全")
                broken("两局换了名字", lambda: (b.rename(away), c.rename(b), away.rename(c)), lambda: (b.rename(away), c.rename(b), away.rename(c)), "齐全")

                def tamper():
                    shutil.copy(d, away)
                    ss.save(d, poke(xt.load(d), lambda r: r["judge"].__setitem__((slice(None), 0), True)))
                broken("裁判的谓词改成一直成立，报表和复算都会跟着变，接触、逐步都对", tamper, lambda: shutil.move(away, d), "谓词")
                was = xt.brief
                broken("报表那边第三条把没对上的也数进去", lambda: setattr(xt, "brief", twisted(xt, "fit = kind[span] == 0", "fit = kind[span] >= 0").brief), lambda: setattr(xt, "brief", was), "重算报表")
        finally:
            run.batch.need_clean = clean
            for k, v in keep.items():
                setattr(run, k, v)
    return out


def both_ways(base, t):
    rec = xt.load(Path(base) / xd.path(t))
    return replays(rec, t)[0], replays(rec, t, raw_rule=True)[1]


def main(out=None, run=None):
    """合成检查。给了 out、run（入口脚本）就连假批次一起走，写 report.json；不给就只走前三样，打印。"""
    t0, hand, wrong, (kind, said_, true) = time.time(), by_hand(), faults(), counter()
    known = f"反例（事先知道的误收，不算没过）：只露平底中间一小块、真的横挪了 {true:.0f} 毫米，状态是“{shape.KINDS[kind]}”，报的只挪了 {said_:.1f} 毫米"
    items = [(f"手算 · {a}", b, c) for a, b, c in hand] + [(f"故意弄错 · {a}", c, b) for a, b, c in wrong] + (whole_batch(run) if run else [])
    passed = all(ok for _, ok, _ in items)
    for a, ok, c in items:
        if run or not ok:
            print("通过  " if ok else "**不通过**", a, f"［{c}］" if c else "")
    print(known)
    print(f"合成检查 {len(items)} 项{'全过' if passed else '没有全过'}：手算 {len(hand)}，故意弄错 {len(wrong)}，假批次 {len(items) - len(hand) - len(wrong)}；{time.time() - t0:.0f} 秒")
    if out is not None:
        run.batch.need_clean()
        run.batch.write_new({Path(out) / "report.json": json.dumps({"passed": passed, "commit": run.batch.head(), "mutants": sum("什么都没弄错" not in a for a, _, _ in wrong), "counter": known, "items": [[a, bool(b), str(c)] for a, b, c in items]}, ensure_ascii=False, indent=1)})
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
