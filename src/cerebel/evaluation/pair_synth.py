"""碗也靠看（Y）的合成检查：不开仿真，不载入看图模型和策略。假策略、假相机借 W、V 的，另写一个假世界：碗是一个三根轴不一样长的椭球，拿在手里跟着手一起挪、一起歪；手会挡住它，也会混进圈里；别的东西都不在老地方正中。三样：
  手算例    去掉手的点、没见过的那一面、跟着手动的起点；拿在手里怎么补；没看到、没了的九份十份；两个拿起来；滑、藏；关一和五条判据的线；编码共用、计时作不作废
  故意弄错  设计第 8 节第 10 条的每一种，另加 X 那一串里还用得上的：改源码（一次只改一处）、改存下的记录；记下是哪一条抓住的，跑到报错的不算抓住
  假批次    照登记的清单从头走一遍，核对、重放、复算、关一、报表全过，再弄坏几样都要停下
跑完以后加的例外（837 号的盘子，第 147 张起，docs/gen2/pair.md）也在这里查：例外里头的放行，出了例外一步的每一种照样抓得住。
外框、参考点、老地方都用假的一套，不读登记的那几张表。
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

from cerebel.evaluation import pair_design as yd
from cerebel.evaluation import pair_run as yr
from cerebel.evaluation import pair_stats as yt
from cerebel.evaluation import plate_synth as ps
from cerebel.evaluation import see_synth as ss
from cerebel.evaluation import shape_synth as xs
from cerebel.perception import look, pair, pair_look, place
from cerebel.perception.place import FEW, FRESH
from cerebel.perception.shape import rotation

OTHER = Path(__file__).resolve().parents[3] / "scripts/gen2_pair_recount.py"
twisted, poke = ss.twisted, ss.poke
script = cache(ps.script)
again = xs.again
BOWL0, PLATE0, UP = ss.BOWL0, ss.PLATE0, ss.UP


# ======================================================================
# 假的几张表
# ======================================================================
HAND = {"单位": "假的", "外框": {"手掌": {"下": [-62.0, -62.0, -165.0], "上": [62.0, 62.0, -55.0]}, "左指": {"下": [-8.0, 0.0, -25.0], "上": [8.0, 12.0, 6.0]}, "右指": {"下": [-8.0, -12.0, -25.0], "上": [8.0, 0.0, 6.0]}}}
SITES = np.array([[0.1 * i, -0.3, 0.9 + 0.01 * i] for i in range(7)])


@cache
def fake_places():
    """参考点照同一个办法量：碗、盘子摆在老地方，看得见那一面的平均离原点多少。"""
    w, f, c = world(), np.zeros(79), []
    for i, p in ((0, BOWL0), (1, [-0.05, 0.13, 0.9]), (2, [-0.2, -0.05, 0.9]), (3, PLATE0)):
        f[10 + 7 * i:17 + 7 * i] = (*p, 1.0, 0.0, 0.0, 0.0)
    _, depth, who = w.picture(f, np.array([0.5, 0.5, 2.0]))
    for k, p in ((1, BOWL0), (0, PLATE0)):
        c.append((1000 * (np.array(p) - w.lens.points(place.shrink(who == k), depth).mean(0))).tolist())
    q = [0.0, 0.0, 0.0, 1.0]
    return {"c": c, "散": [[0.0] * 3] * 2, "Q0": [[0.0, 0.0, 0.6, 0.8], [0.0, 0.0, 0.8, 0.6]], "obj_pos": [BOWL0.tolist(), [-0.05, 0.13, 0.9], [-0.2, -0.05, 0.9], PLATE0.tolist()], "obj_quat": [q] * 4, "site_pos": SITES.tolist(), "fixture_qpos": [0.0] * 4}


@contextlib.contextmanager
def pretend():
    """走合成检查的时候，几张表换成假的；给复算那份的写在一个临时目录里。"""
    keep = yd.boxes, yd.places
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "pair_hand.json").write_text(json.dumps(HAND))
        (Path(d) / "pair_places.json").write_text(json.dumps(fake_places()))
        yd.boxes, yd.places = (lambda: [[v["下"], v["上"]] for v in HAND["外框"].values()]), fake_places
        script(OTHER).tables(d)
        try:
            yield Path(d)
        finally:
            yd.boxes, yd.places = keep


# ======================================================================
# 假世界
# ======================================================================
AXES, MIDDLE, BALL = np.array([0.050, 0.043, 0.030]), np.array([0.0, 0.0, 0.030]), (0.11, 0.045)      # 椭球的三根半轴，中心离原点；手是一个球：离手多高，半径


class World(xs.World):
    """盘子照 X 的假世界：中间平，边沿翘；碗换成椭球。"""

    def egg(self, at, q):
        R = yt.matrix(np.r_[q[1:], q[0]])
        mid = at + R @ MIDDLE
        k = self.near(mid, AXES.max())
        a, b = self.ray[k] @ R / AXES, (ps.POSE[0] - mid) @ R / AXES
        A, B = np.square(a).sum(-1), a @ b
        D = B * B - A * (b @ b - 1)
        return k, np.where(D > 0, (-B - np.sqrt(np.maximum(D, 0))) / A, np.inf)

    def picture(self, flat, eef):
        q = lambda i: flat[10 + 7 * i:13 + 7 * i]
        depth, who = self.table_depth.copy(), np.full(self.table_depth.shape, 8, np.int8)
        for i, (k, d) in ((0, self.dish(q(3), flat[34:38])), (1, self.egg(q(0), flat[13:17])), (7, self.ball(eef + [0, 0, BALL[0]], BALL[1]))):
            hit = d < depth[k]
            depth[k][hit], who[k][hit] = d[hit], i
        rgb = np.stack([ps.COLOR[who], (depth * 4000 % 256).astype(np.uint8), (depth * 100 % 256).astype(np.uint8)], -1)
        return rgb, depth.astype(np.float32), who


@cache
def world():
    return World()


class Glass(ss.Glass):
    def __init__(self):
        super().__init__()
        self.world = world()

    def shoot(self, flat):
        rgb, depth, who = self.world.picture(flat, flat[1:4])
        return rgb, depth, [who == 1, who == 0], np.array([flat[10:13], flat[31:34]])


def odd(t):
    """这个编号有什么特别：几支共用的是世界里的事；trick 只有看图那支有：哪一样的跟踪从第几张起出事，出什么事。"""
    e, mine = t["episode"], t["arm"] == yd.PAIR
    trick = {3: (0, "hand", 12), 7: (1, "bowl", 14), 11: (0, "blink", 47), 13: (1, "dark", 52), 15: (0, "mix", 20)}.get(e % 17) if mine else None
    return Sp(plan=ss.Plan(miss=0.024 + 0.001 * (e % 12) if e % 13 == 3 else 0.0, fidget=e % 19 == 4, slick=e % 40 == 20), bump=(e + 7 * mine) % 41 == 5, slip=e % 31 == 6, touch=(e + mine) % 37 == 7, fussy=e % 23 == 9, push=0.022 if e % 11 == 5 else 0.0, tip=7.0 if e % 5 == 2 else 0.0, trick=trick)


class Tracker(ps.Tracker):
    """照颜色跟。hand 整个圈到手上；bowl 整个圈到碗上；mix 圈里混进手；blink、dark 从那一张起九张、十三张看不见。按名字找到、重新起步，就好了（看不见的照样看不见）。"""
    trick = None

    def start(self, box=None, outline=None):
        super().start(box, outline)
        self.n, self.fooled = getattr(self, "n", 0), self.trick is not None and not getattr(self, "n", 0)

    def follow(self, rgb):
        a = rgb[..., 0]
        if self.color is None:
            x = self.told[0]
            many = np.bincount(a[int(x[1]):int(np.ceil(x[3])), int(x[0]):int(np.ceil(x[2]))].ravel(), minlength=256)
            self.color = int(max(ps.COLOR[0], ps.COLOR[1], key=lambda c: many[c]))
        self.time[0] += 0.018 + 0.002 * (int(rgb[::64, ::64, 1].sum()) % 5)
        m, self.n = a == self.color, self.n + 1
        if self.trick and self.n > self.trick[1]:
            kind = self.trick[0]
            if self.n <= self.trick[1] + {"dark": 13, "blink": 9}.get(kind, 0):
                return np.zeros_like(m), -5.0
            if kind == "mix":
                m = m | (a == ps.COLOR[7])
            elif kind in ("hand", "bowl") and self.fooled:
                m = a == ps.COLOR[7 if kind == "hand" else 1]
        return m, 5.0 if m.sum() >= 60 else -5.0


class Finder:
    """两样一起报：看得见 400 个像素以上才找得到。"""

    def __init__(self, time_):
        self.time, self.asked = time_, 0

    def __call__(self, rgb, names, target):
        if tuple(names) != ps.pd.NAMES:
            raise ValueError("名字不对")
        self.time[0] += 0.16
        self.asked += 1
        every = []
        for name, k in zip(yd.NAMES, (1, 0)):
            m = rgb[..., 0] == ps.COLOR[k]
            every += [[name, 0.8, ps.pl.edges(m).tolist()]] if m.sum() >= 400 else []
        return look.best(every, target)


class Fake(yr.Link):
    """新的眼睛，不另起进程，一样走管道的格式。"""

    def __init__(self, Eye, tricks=(None, None)):
        self.time, self.finder = [0.0], "gdino"
        self.eye = Eye([Tracker(self.time), Tracker(self.time)], Finder(self.time), clock=lambda: 0.6 * self.time[0])
        for t, v in zip(self.eye.trackers, tricks):
            t.trick = v
        self.hello = {"pid": 1, "find": "gdino", "pair": True, "free": True, "share": False, "barred": []}

    def ask(self, head, **arrays):
        self.told[" ".join([head["do"], *sorted({*head, *arrays} - {"do"})])] += 1
        there, back = io.BytesIO(), io.BytesIO()
        place.put(there, head, **arrays)
        pair_look.serve(self.eye, io.BufferedReader(io.BytesIO(there.getvalue())), back, lambda: {"barred": [], "memory": 2 ** 31})
        back.seek(0)
        return place.get(back)


GLASS = {}
quat = lambda R: np.array([0.0, 0.0, 0.0, 1.0]) if np.allclose(R, np.eye(3)) else from_matrix(R)


def from_matrix(R):
    return script(OTHER).quat_of(R)


class Ground:
    """假的真跑：接口和 pair_run.Real 一样。手照那套数走，爪子合上就抓住够得着的碗，张开就放下；拿着的时候手慢慢歪、慢慢转，碗跟着。真的拿起来、张爪、合爪，照场景那条规矩自己认。late：故意弄错用，滑盘子晚一步。"""

    def __init__(self, t, eyes=None, late=0):
        self.t, self.eyes, self.odd, self.n, self.late = t, eyes, odd(t), 0, late
        r = np.random.default_rng([7, t["episode"] % 50])
        self.bowl, self.plate = BOWL0 + [*r.uniform(-0.012, 0.012, 2), 0], PLATE0 + [*r.uniform(-0.006, 0.006, 2), 0]
        self.cheese, self.bottle = np.array([-0.05, 0.13, 0.9]) + r.uniform(-0.01, 0.01, 3), np.array([-0.2, -0.05, 0.9]) + r.uniform(-0.01, 0.01, 3)
        self.sites, self.knobs = SITES + r.uniform(-0.01, 0.01, (7, 3)), r.uniform(0.001, 0.002, 4)
        self.placed = {"moved": None, "offset": [0.0, 0.0], "tries": [], "beside": {"akita_black_bowl_1": [], "plate_1": []}}
        if t["cell"] in (yd.MUG, yd.MOVED):
            a = yd.angles(t["cell"], t["episode"])[0]
            v = 0.05 * np.array([np.cos(a), np.sin(a)])
            self.placed |= {"moved": "akita_black_bowl_1" if t["cell"] == yd.MUG else "plate_1", "offset": v.tolist(), "tries": [{"angle": a, "why": None}]}
            if t["cell"] == yd.MUG:
                self.bowl[:2] += v
            else:
                self.plate[:2] += v
        self.vec = np.r_[yr.ag.vector(t["vector"]), 0.0] if t["vector"] else np.zeros(3)
        self.hand, self.Rh, self.v, self.gap = np.array([-0.2, 0.02, 1.08]), np.diag([1.0, -1.0, -1.0]), np.zeros(3), 0.08
        self.Rb, self.Rp = yt.matrix([0.0, 0.0, 0.6, 0.8]), yt.matrix([0.0, 0.0, 0.8, 0.6])
        self.grip = self.lift = self.let = self.shut = self.down = None
        self.rows, self.slides, self.judge, self.turned = {}, [], Sp(rows=[]), 0

    # ---------------- 状态 ----------------
    def flat(self):
        f = np.zeros(79)
        f[0], f[1:4] = self.n * 0.05, self.hand
        for i, (p, R) in enumerate(((self.bowl, self.Rb), (self.cheese, np.eye(3)), (self.bottle, np.eye(3)), (self.plate, self.Rp))):
            q = quat(R)
            f[10 + 7 * i:17 + 7 * i] = (*p, q[3], *q[:3])
        return f

    def state(self):
        return {"obj_pos": np.array([self.bowl, self.cheese, self.bottle, self.plate]), "obj_quat": np.array([quat(self.Rb), [0, 0, 0, 1.0], [0, 0, 0, 1.0], quat(self.Rp)]), "site_pos": self.sites.copy(), "fixture_qpos": self.knobs.copy(), "eef_pos": self.hand.copy(), "eef_quat": quat(self.Rh), "gripper_qpos": np.array([self.gap / 2, -self.gap / 2])}

    def keep(self, state):
        for k, v in state.items():
            self.rows.setdefault(f"state_{k}", []).append(v)
        self.rows.setdefault("flat", []).append(self.flat())

    def start(self):
        if self.t["batch"] in yd.NONE:
            self.hide()
        s = self.state()
        self.keep(s)
        if self.eyes:
            self.eyes.begin(self, self.t)
        return s

    def hide(self):
        setattr(self, self.t["hide"], np.array(yd.UNDER[self.t["hide"]]))

    # ---------------- 走一步 ----------------
    def push(self, s):
        """第 s 步执行命令以前：滑一段，或者藏起来。"""
        what, start = self.t["slide"], None if self.lift is None else self.lift + self.late
        if self.t["batch"] in yd.GONE:
            due = s == (yd.DROP if self.t["hide"] == yd.BOWL else (self.lift or -9) + 1)
        else:
            due = what == "thing" and self.shut is None and 10 < s <= 20 or what == "goal" and start is not None and self.let is None and start < s <= start + 10
        if due:
            a = self.flat()
            if self.t["batch"] in yd.GONE:
                self.hide()
            elif what == "thing":
                self.bowl = self.bowl + self.vec / 10
            else:
                self.plate = self.plate + self.vec / 10
            self.slides.append((s, a, self.flat()))

    def step(self, cmd, held, action, fresh):
        s = self.n + 1
        self.push(s)
        self.v = 0.6 * self.v + 0.4 * 0.0135 * np.clip(cmd[:3], -1, 1)
        self.hand, self.n = self.hand + self.v, s
        if self.grip is not None and not held and self.turned < 30:
            self.turned += 1
            self.Rh = rotation(np.radians(0.2) * np.array([0.6, 0.64, 0.48])) @ self.Rh
        if cmd[6] > 0 and self.grip is None and np.linalg.norm(self.bowl - self.hand) < 0.02:
            self.grip = self.Rh.T @ (self.bowl - self.hand), self.Rh.T @ self.Rb
        if cmd[6] < 0 and self.grip is not None:
            self.grip, self.down = None, s
            on = np.hypot(*(self.bowl - self.plate)[:2]) < 0.06
            if on:
                self.plate = self.plate + [0, self.odd.push, 0]
                self.bowl = self.bowl + [0, self.odd.push, 0]
                self.Rp = rotation(np.radians(self.odd.tip) * np.array([0, 1.0, 0])) @ self.Rp
            self.bowl, self.Rb = np.r_[self.bowl[:2], self.plate[2] + UP if on else BOWL0[2]], yt.matrix([0.0, 0.0, 0.6, 0.8])
        if cmd[6]:
            self.gap = 0.02 if cmd[6] > 0 else 0.08
        if self.grip is not None:
            self.bowl, self.Rb = self.hand + self.Rh @ self.grip[0], self.Rh @ self.grip[1]
        elif held > 5 and self.odd.slip and self.down is not None:
            self.bowl = self.bowl + [0.004, 0, 0]
        if self.odd.bump and s == 30:
            self.bottle = self.bottle + [0.03, 0, 0]
        if cmd[6] > 0 and self.shut is None:
            self.shut = s
        if cmd[6] < 0 and self.lift is not None and self.let is None:
            self.let = s
        if self.lift is None and cmd[6] > 0 and self.bowl[2] - self.rows["state_obj_pos"][0][0, 2] > 0.03 and self.gap >= 0.002:
            self.lift = s
        won = not self.odd.fussy and self.grip is None and np.hypot(*(self.bowl - self.plate)[:2]) < 0.03 and self.bowl[2] >= self.plate[2] and self.plate[2] > 0.5
        near = self.grip is not None
        on = (near, near or self.odd.touch and self.down is not None, False)
        self.judge.rows.append((bool(won), *map(bool, on)))
        st_ = self.state()
        self.keep(st_)
        for k, v in (("action_policy", np.full(7, np.nan) if action is None else np.array(action, float)), ("action_cmd", np.array(cmd, float)), ("held", held), ("sampled", bool(fresh)), ("own", -1 if held else int(won)), ("contact_mask", (np.array(on, np.uint32) << np.uint32(24)) | np.uint32(s % 7))):
            self.rows.setdefault(k, []).append(v)
        return st_

    def look(self, n, state):
        return self.eyes.look(n, self.flat(), state) if self.eyes else None

    # ---------------- 记 ----------------
    def fixture_placement(self):
        return ss.FIXED

    def record(self, moved):
        n, a = len(self.slides), self.t["slide"]
        told = {"goal_true_at_start": False, "slid": {"piece": (self.vec / 10).tolist() if a else None, "lift": self.lift, "pieces": n}, "placed": self.placed, "steps": self.n, "scene_name": "假的", "lift": self.lift, "let": self.let, "shut": self.shut}
        out = {k: np.array(v) for k, v in self.rows.items()} | {"fixture_names": np.array(list(ss.FIXED)), "fixture_pos": np.array([p for p, _ in ss.FIXED.values()]), "fixture_quat": np.array([q for _, q in ss.FIXED.values()])}
        if not moved:
            return out, told
        steps = [s for s, _, _ in self.slides]
        return out | {"contact_class": np.array(["finger_l", "finger_r", "palm"]), "judge": np.array(self.judge.rows, bool), "slide_step": np.array(steps, np.int16), "slide_on": np.isin(np.arange(1, self.n + 1), steps), "slide_before": np.array([a for _, a, _ in self.slides]).reshape(n, 79), "slide_after": np.array([b for *_, b in self.slides]).reshape(n, 79)}, told


def build(run=yr, wire=None, seen=None, form=None):
    """接线的几个模块，弄错的时候换成改过的：wire 是 W 的 see，seen 是眼睛的进程，form 是对形状那一份。"""
    if wire is not None:
        run = again(yr) if run is yr else run
        run.se = wire
    if form is not None:
        seen = seen or again(pair_look)
        seen.One, seen.Hand = form.One, form.Hand
    return Sp(play=run.play, pack=run.pack, replay=run.replay, Eyes=run.Eyes, Places=run.Places, Eye=(seen or pair_look).Eye)


PLAIN = build()


def one(t, base=yd.OUT, how=PLAIN, meta=None, late=0, centres=None):
    """假跑清单里的一项 → (存下的样子, 整张彩色)。base：滑的向量到哪个输出根目录里读。"""
    at, eyes = yd.located(t, base), None
    if t["arm"] in yd.EYED:
        tricks = [None, None]
        if odd(t).trick:
            i, kind, n = odd(t).trick
            tricks[i] = (kind, n)
        eyes = how.Eyes(GLASS.setdefault("g", None) or Glass(), Fake(how.Eye, tricks), centres or fake_places()["c"])
    env = Ground(at, eyes, late)
    arrays, told, rgb = how.pack(how.play(kit(t), at, env, ss.SPEC, ss.CTL, ss.TEXT, how.Places(fake_places()) if t["arm"] in yd.BY_EYE else None), env, ss.TEXT)
    told["offset"] = at["vector"] and yr.ag.vector(at["vector"])
    return dict(arrays, meta=json.loads(json.dumps(told | ss.stamp() | t | (meta or {}), ensure_ascii=False))), rgb


kit = lambda t: ss.kit_of(odd(t).plan)
item = lambda t: {"batch": t["batch"], "cell": t["cell"], "arm": t["arm"], "episode": t["episode"], "path": yd.path(t)}
PLAN = {"commit": "假的提交", "ckpt_sha256": "假的模型", "ema": "假的", "share": False}


# ======================================================================
# 手算例
# ======================================================================
def egg(at=(0, 0, 0), turn=(0, 0, 0), only=None):
    """碗挪了 at（毫米）、转了 turn（转动向量，度）的一张 → (圈, 深度)。绕原点转。"""
    w, q = world(), from_matrix(rotation(np.radians(turn)))
    k, d = w.egg(BOWL0 + np.array(at) / 1000, np.r_[q[3], q[:3]])
    ring, depth = np.zeros((512, 512), bool), np.zeros((512, 512), np.float32)
    ring[k], depth[k] = np.isfinite(d), np.where(np.isfinite(d), d, 0)
    if only is not None:
        p = 1000 * (w.lens.pos + w.ray * depth[..., None] - BOWL0)
        ring &= only(p[..., 0], p[..., 1], p[..., 2])
    return ring, depth


AFAR = (np.array([0.5, 0.5, 2.0]), np.diag([1.0, -1.0, -1.0]), (0.04, -0.04))


def seen(*views):
    """连着看几张 → [(状态, 报的原点比真的原来那个挪了几毫米, 竖轴, 那一行, 去掉了几个)]。views：(圈, 深度, 看得见八成没有, 手)。"""
    s, out = pair.One(world().lens, pair.Hand([[v["下"], v["上"]] for v in HAND["外框"].values()]), fake_places()["c"][0]), []
    for n, (ring, depth, wide, hand) in enumerate(views):
        m, p, gone = s.clean(ring, depth, hand)
        got = s.look(n, FRESH if len(p) >= 200 else FEW, m, p, wide, hand)
        out.append((got["kind"], 1000 * (s.pos - BOWL0), s.R[:, 2], got, gone))
    return out


def told(T, kinds=lambda m, i: 0, a=lambda m: m + 1, pos=None, axis=lambda m, i: pair.UP):
    """一串写好的报告：第 m 张、第 i 样。没对上的留着上一次对上的。"""
    pos, of, out = pos or (lambda m, i: np.array([0.01 * m, 0, 1.0 + i])), [0, 0], []
    for m in range(T):
        things = []
        for i in range(2):
            of[i] = m if kinds(m, i) == 0 else of[i]
            things.append({"pos": np.array(pos(of[i], i), float), "axis": np.array(axis(of[i], i), float), "of": of[i], "kind": kinds(m, i)})
        out.append({"a": 0 if m == 0 else a(m), "things": things})
    return out


def acted(claw, bowl, plate=lambda n: PLATE0, kinds=lambda m, i: 0, a=lambda m: m + 1, seen_at=None, arm=yd.PAIR):
    """照写好的一串走 play。claw(n) 第 n 步的爪子；bowl(n)、plate(n) 走完第 n 步真的在哪；seen_at(m, i) 第 m 张看到在哪，不给就是真的。手在碗上面 5 毫米，两指隔 2 厘米。"""
    N = 325                                                         # 走满 300 步也够
    states = [{"obj_pos": np.array([bowl(n), [0, 0.2, 0.9], [-0.2, 0, 0.9], plate(n)], float), "obj_quat": np.tile([0.0, 0, 0, 1], (4, 1)), "site_pos": np.zeros((7, 3)), "fixture_qpos": np.zeros(4), "eef_pos": np.array(bowl(n)) + [0, 0, 0.005], "eef_quat": np.array([1.0, 0, 0, 0]), "gripper_qpos": np.array([0.01, -0.01])} for n in range(N)]
    look_ = seen_at or (lambda m, i: bowl(m) if i == 0 else plate(m))
    return yr.play(ss.kit_of(ss.Claws(claw)), yd.task(yd.MAIN, yd.HERE, arm, 800), yr.Tape(states, told(N, kinds, a, look_) if arm == yd.PAIR else []), ss.SPEC, ss.CTL, ss.TEXT, yr.Places(fake_places()))


ON, LOW = PLATE0 + [0.01, 0, UP], BOWL0
F = lambda lo, hi=0: {"lo": Fraction(lo), "hi": Fraction(hi)}


def by_hand():
    """→ [(项, 对不对, 说明)]。每一个数都是先手算好写在这里的。"""
    out, num = [], yt.rules()
    add = lambda name, ok, text="": out.append((name, bool(ok), str(text)))
    near = lambda a, b, tol: np.abs(np.asarray(a) - b).max() < tol
    tilt_of = lambda z, want: yt.between(z, rotation(np.radians(want))[:, 2])
    whole = (*egg(), True, AFAR)
    # 对形状、参考点
    a = seen(whole, (*egg((5, -4, 3), (4, -3, 0)), True, AFAR))
    add("参考点跟着转：挪了 7 毫米、歪了 5 度，报的原点差不到 0.5 毫米，竖轴差不到 0.3 度；要是参考点不跟着转会差 2.5 毫米以上", a[0][0] == a[1][0] == 0 and near(a[0][1], 0, 1e-9) and near(a[1][1], (5, -4, 3), 0.5) and tilt_of(a[1][2], (4, -3, 0)) < 0.3 and np.linalg.norm(rotation(np.radians([4, -3, 0])) @ fake_places()["c"][0] - fake_places()["c"][0]) > 2, (np.round(a[1][1], 2).tolist(), round(tilt_of(a[1][2], (4, -3, 0)), 2)))
    flip = np.diag([1.0, -1.0, -1.0])
    ring, depth = egg()
    w = world()
    k, d = w.ball(BOWL0 + [0, 0.06, 0.05 + BALL[0]], BALL[1])
    both, deep = ring.copy(), depth.copy()
    hit = np.isfinite(d) & (~ring[k] | (d < depth[k]))
    both[k] |= hit
    deep[k] = np.where(hit, d, deep[k])
    pose = (BOWL0 + [0, 0.06, 0.05], flip, (0.04, -0.04))
    a = seen(whole, (both, deep, True, pose))
    clean = int((place.shrink(both) & both).sum())
    add("手混进圈里：手上的点全去掉，剩下的照样对上，原点差不到 0.3 毫米；去掉的个数 = 圈收过以后手占的像素", a[1][0] == 0 and near(a[1][1], 0, 0.3) and a[1][4] >= int(place.shrink(both).sum() - place.shrink(ring).sum()) > 100, (a[1][4], clean))
    a = seen(whole, (*egg(only=lambda x, y, z: y < 20), False, (BOWL0 + [0.0, 0.1, 0.4], flip, (0.04, -0.04))))
    add("手动了 60 厘米、碗没动，只露出七成：从上一次的起就对上了，不去试跟着手的，原点不动", a[1][0] == 0 and a[1][3]["start"] == 0 and np.isnan(a[1][3]["three"][1]) and near(a[1][1], 0, 0.3), a[1][3]["three"])
    move, turn = np.array([30.0, 40.0, 60.0]), (0, 0, 12)
    R = rotation(np.radians(turn))
    hand0, hand1 = (BOWL0 + [0.01, 0, 0.02], flip, (0.01, -0.01)), None
    hand1 = (BOWL0 + move / 1000 + R @ np.array([0.01, 0, 0.02]), R @ flip, (0.01, -0.01))
    a = seen((*egg(), True, hand0), (*egg(move, turn), False, hand1), (*egg(move, turn), False, hand1))
    add("长在手上走了 78 毫米、转了 12 度：从上一次的对不上，跟着手的对上；第三张又从上一次的起", [v[0] for v in a] == [0, 0, 0] and [v[3]["start"] for v in a] == [-1, 1, 0] and a[1][3]["three"][0] < 0.6 and near(a[1][1], move, 0.5), (a[1][3]["three"], np.round(a[1][1], 2).tolist()))
    fixed = (BOWL0 + [0.01, 0, 0.02], flip, (0.01, -0.01))
    a = seen((*egg(), True, fixed), (*egg(move, turn), False, fixed))
    add("同样挪开，手没动、看得见不到八成：不许从头对，没对上，位置、竖轴都留着", a[1][0] == 4 and np.isnan(a[1][3]["three"][2]) and near(a[1][1], 0, 1e-9) and a[1][2].tolist() == [0, 0, 1], a[1][3]["three"])
    big = (0, 70, 0)
    a = seen(whole, *((*egg((0, 0, 0), (0, v, 0)), True, AFAR) for v in range(5, big[1] + 1, 5)))
    last = a[-1][3]
    add("慢慢歪到 70 度，翻出开局没见过的一面：一路都对上，原点差不到 0.5 毫米，竖轴差不到 2 度；最后一张有没见过的，不把它算成对不上，几成才高过对得上的占全部的", all(v[0] == 0 for v in a) and near(a[-1][1], 0, 0.5) and tilt_of(a[-1][2], big) < 2 and last["unseen"] > 0.02 and last["fit"] > last["fit"] * (1 - last["unseen"]) + 0.01, (round(last["unseen"], 3), round(last["fit"], 3), round(tilt_of(a[-1][2], big), 2)))
    flat = np.where(ring, depth + 0.05, 0).astype(np.float32)       # 同样的圈，里面全是后面 5 厘米的东西
    a = seen(whole, (ring, flat, False, AFAR))
    add("整个圈落到后面 5 厘米的东西上：全是“没见过的”，对得上的不到三成，几成记 0，没对上", a[1][0] == 4 and a[1][3]["three"][0] == 0 and near(a[1][1], 0, 1e-9), a[1][3])
    m = pair.Mould(w.lens, *(lambda s: s.clean(*egg(), AFAR)[:2])(pair.One(w.lens, pair.Hand([[[-1] * 3, [1] * 3]] * 3), (0, 0, 0))))
    q = m.x[np.isfinite(m.facing[..., 0])][::10]
    back = q - 12 * np.asarray(w.lens.mat)[:, 2]                    # 沿相机前方再远 12 毫米
    wide = q + 300 * np.asarray(w.lens.mat)[:, 0]                   # 横着挪到圈外
    got = [m.score(np.r_[q[:a], back[:b], wide[:c]], np.zeros(3), np.eye(3)) for a, b, c in ((60, 40, 0), (60, 0, 40), (30, 70, 0), (29, 71, 0))]
    add("几成 = 对得上的 ÷ 见过的：六十个对得上、四十个没见过是十成；四十个在圈外是六成；三十个对得上正好三成，算数；二十九个不算，记 0", [round(v, 9) for v, _ in got] == [1.0, 0.6, 1.0, 0.0] and [round(v, 9) for _, v in got] == [0.4, 0.0, 0.7, 0.71], got)
    s = pair.One(w.lens, pair.Hand([[[-1] * 3, [1] * 3]] * 3), (0, 0, 0))
    s.look(0, FRESH, *s.clean(*egg(), AFAR)[:2], True, AFAR)
    said = iter([(0.89, 0.89, 0.95), (0.9, 0.99, 0.99), (0.5, 0.5, 0.5), (0.5, 0.55, 0.61), (0.61, 0.59, 0.99)])
    rows = []
    for shares in said:
        every = iter(shares)
        s.model.fit = lambda q, t, R, every=every: (np.zeros(3), np.eye(3), next(every), 0.0, 1)
        g = s.look(1, FRESH, *s.clean(*egg(), AFAR)[:2], True, AFAR)
        rows.append((g["start"], int(np.isfinite(g["three"]).sum()), g["kind"]))
    add("三个起点：一样多留前面的；正好九成不再试；前两个都不到六成、看得见八成，才从头；取对得上多的", rows == [(0, 2, 0), (0, 1, 0), (0, 3, 4), (2, 3, 0), (0, 2, 0)], rows)
    c = pair.Clock()
    add("钟：平常第 m + 1 步到手；只有第 10 张找：第 10、11 张都在第 14 步到，第 20 张第 22 步，第 21 张第 22 步，回到只晚一步", [c.take(m == 10) for m in range(23)] == [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 14, 15, 16, 17, 18, 18, 19, 20, 21, 22, 22, 23])
    # 一个进程里两样
    fake = Fake(pair_look.Eye)
    glass = Glass()
    eyes = yr.Eyes(glass, fake, fake_places()["c"])
    eyes.begin(Sp(), yd.task(yd.TIME, yd.HERE, yd.PAIR, 800))
    g = Ground(yd.task(yd.TIME, yd.HERE, yd.PAIR, 800))
    fake.eye.trackers[0].trick, fake.eye.trackers[1].trick = ("dark", 1), ("dark", 1)
    for n in range(12):
        eyes.look(n, g.flat(), g.state())
    add("两样都从第 1 张起看不见：第 10 张两样都要找，只问一次；一共问了两次（第 0 张、第 10 张）", fake.eye.finder.asked == 2 and [r["looked"] for r in eyes.rows[0]] == [r["looked"] for r in eyes.rows[1]] == [n in (0, 10) for n in range(12)] and eyes.rows[0][10]["found"] and [s["a"] for s in eyes.shots[9:]] == [10, 14, 14])
    # 手上的、补
    P = yr.Places(fake_places())
    H = lambda n: {"eef_pos": np.array([0.01 * n, 0.02 * n, 1.0]), "eef_quat": np.array([0.0, 0.0, np.sin(0.05 * n), np.cos(0.05 * n)]), "gripper_qpos": np.zeros(2), "obj_pos": np.full((4, 3), 9.0), "obj_quat": np.full((4, 4), 0.5), "site_pos": np.full((7, 3), 9.0), "fixture_qpos": np.full(4, 9.0)}

    def carried_by(slow, lifted, opened, at, kinds=lambda m, i: 0):
        """手每步走 (1, 2) 厘米、绕竖轴转 0.1 弧度；第 m 张看到碗在 (1 + 0.01 m, 0, 1)、竖轴歪 0.1 弧度；第 m + slow 步到手。→ 第 at 步交给中间层的。"""
        f = yr.Feed(True, [0, 3], P)
        lean = np.array([np.sin(0.1), 0, np.cos(0.1)])
        for r in told(at + 1, kinds, lambda m: m + slow, lambda m, i: (1 + 0.01 * m, 0, 1.0), lambda m, i: lean):
            f.add(r)
        f.lifted = lambda: lifted if lifted is not None and lifted <= f.n - 1 else None
        for n in range(at + 1):
            f.arrive(n, H(n))
            f.opened = opened is not None and n >= opened
            got = f.dress(H(n))
        return f, got

    def by_rule(of, n):
        """手算：从第 of 张搬到第 n 步。绕竖轴转 0.1 (n − of)。"""
        a, (c, s) = 0.1 * (n - of), (np.cos(0.1 * (n - of)), np.sin(0.1 * (n - of)))
        x, y = 1 + 0.01 * of - 0.01 * of, -0.02 * of
        return np.array([0.01 * n + c * x - s * y, 0.02 * n + s * x + c * y, 1.0]), np.array([np.sin(0.1) * np.cos(a), np.sin(0.1) * np.sin(a), np.cos(0.1)])
    f, got = carried_by(1, 5, None, 9)
    p, z = by_rule(8, 9)
    axis = pair.matrix(pair.times(got["obj_quat"][0], [0, 0, -0.6, 0.8])) @ pair.UP
    add("拿在手里，晚一步：碗从第 8 张搬到第 9 步，位置、歪都照手转过来；盘子不搬；规则乙那一份没补", near(got["obj_pos"][0], p, 1e-12) and near(axis, z, 1e-12) and got["obj_pos"][3].tolist() == [1.08, 0, 1.0] and f.plain["obj_pos"][0].tolist() == [1.08, 0, 1.0] and f.rows[-1][4], np.round(got["obj_pos"][0], 4).tolist())
    add("晚两步、四步：从第 7 张、第 5 张搬", all(near(carried_by(k, 5, None, 9)[1]["obj_pos"][0], by_rule(9 - k, 9)[0], 1e-12) for k in (2, 4)))
    f, got = carried_by(1, 5, None, 9, lambda m, i: 4 if i == 0 and m in (7, 8) else 0)
    add("第 7、8 张没对上：接着从第 6 张搬，不改成别的", near(got["obj_pos"][0], by_rule(6, 9)[0], 1e-12) and f.rows[-1][2] == [6, 8])
    edge = [carried_by(1, c, o, 9)[0].rows[-1][4] for c, o in ((9, None), (8, None), (None, None), (5, 9), (5, 10), (5, None))]
    add("从认了拿起来的下一步起搬，到张爪的前一步为止：正好这一步认的不搬，上一步认的搬；没认的不搬；这一步张了爪不搬，下一步才张的搬", edge == [False, True, False, False, True, True], edge)
    add("别的东西一律是老地方，手自己的照真的", got["obj_pos"][1].tolist() == fake_places()["obj_pos"][1] and np.array_equal(got["site_pos"], SITES) and got["fixture_qpos"].tolist() == [0] * 4 and np.array_equal(got["eef_pos"], H(9)["eef_pos"]) and np.array_equal(got["gripper_qpos"], np.zeros(2)))
    add("看真值的原样转交", (lambda s: yr.Feed(False, [0, 3], None).dress(s) is s)(H(0)))
    # 走 play：认、没了、报
    up = lambda c: lambda n: LOW + [0, 0, 0.05 if n >= c else 0.0]
    close = lambda n: 1.0 if n >= 5 else -1.0
    r = acted(close, up(20))
    add("真的第 20 步拿起来，晚一步看：中间层第 21 步认，第 22 步起补", r["changed"] == 21 and [n for n, v in enumerate(r["feed"].rows) if v[4]][0] == 22 and r["opened"] is None, r["changed"])
    r = acted(close, up(20), arm=yd.IDEAL)
    add("完美的眼睛一样：第 21 步认，第 22 步起补", r["changed"] == 21 and [n for n, v in enumerate(r["feed"].rows) if v[4]][0] == 22)
    lost = lambda first, last, i=0: lambda m, j: 4 if j == i and first <= m <= last else 0
    search = lambda first: lambda m: (lambda c: [c.take(k == first + 9) for k in range(m + 1)][-1])(pair.Clock())      # 第 10 份没对上的那一张按名字找
    ends = [acted(close, up(50), kinds=lost(11, last, i), a=search(11)) for last, i in ((21, 0), (21, 1))]
    add("第 20、21 张都没对上：第 24 步停，报是哪一样；一直没拿起来也能停", [r["event"] for r in ends] == [{"kind": "碗不见了", "step": 24}, {"kind": "盘子不见了", "step": 24}] and all(len(r["sent"]) == 44 for r in ends), [r["event"] for r in ends])
    fine = acted(close, up(400), kinds=lost(11, 20), a=search(11))
    add("第 20 张没对上、第 21 张对上了，同一步到：先收齐再数，不停", fine["event"] == {"kind": "没报", "step": 300}, fine["event"])
    fine = acted(close, up(400), kinds=lost(11, 19))
    add("连着九份没对上：不停", fine["event"] == {"kind": "没报", "step": 300}, fine["event"])
    r = acted(close, up(50), kinds=lambda m, j: 2 if m >= 11 else 0)
    add("两样都没了：报碗；第 10 份到手的那一步（第 21 步）停", r["event"] == {"kind": "碗不见了", "step": 21}, r["event"])
    drop = lambda n: 1.0 if 5 <= n < 30 else -1.0
    r = acted(drop, lambda n: LOW + [0, 0, 0.05 if 20 <= n < 30 else 0.0], kinds=lost(31, 300))
    add("认了拿起来以后张过爪，就不再查没了：第 31 张起一直没对上，走满 300 步没报", r["event"] == {"kind": "没报", "step": 300} and r["opened"] == 30, (r["event"], r["opened"]))
    away = acted(close, up(20), kinds=lambda m, j: 1 if (m, j) in ((0, 0), (0, 1)) else 0)
    some = acted(close, up(20), kinds=lambda m, j: 1 if (m, j) == (0, 1) else 0)
    add("第 0 张没看清：一步不动，报是哪一样；两样都没看清报碗", [v["event"] for v in (away, some)] == [{"kind": "没看到碗", "step": 0}, {"kind": "没看到盘子", "step": 0}] and not away["sent"] and away["mid"] is None)
    on = lambda n: ON if n >= 40 else LOW + [0, 0, 0.05 if n >= 20 else 0.0]
    done = lambda n: 1.0 if 5 <= n < 40 else -1.0
    r = acted(done, on)
    add("放好了：第 40 步张爪、碗到盘子上；晚一步看，第 41～43 步凑满五步里三步，连着 12 步，第 54 步报，两样都对上", r["event"] == {"kind": "放好了", "step": 54, "age": [1, 1], "state": ["对上了"] * 2}, r["event"])
    r = acted(done, on, kinds=lambda m, j: 4 if j == 1 and 50 <= m <= 55 else 0)
    add("同样，盘子第 50～55 张没对上：碗对上了也不报，计数照样往下数，第 57 步才报", r["event"]["kind"] == "放好了" and r["event"]["step"] == 57, r["event"])
    wrong = lambda m, i: (PLATE0 if i else ON + [0.04, 0, 0]) if m >= 40 else on(m) if i == 0 else PLATE0
    r = acted(done, on, seen_at=wrong)
    add("规则乙只看眼睛报的：真的在盘子上、报的偏了 5 厘米，一直不报", r["event"]["kind"] == "没报", r["event"])
    # 两个拿起来
    z = np.zeros(61)
    z[20:] = 0.05
    rec = {"action_cmd": np.c_[np.zeros((60, 6)), np.where(np.arange(1, 61) >= 40, -1.0, 1.0)], "state_gripper_qpos": np.tile([0.01, -0.01], (61, 1)), "state_obj_pos": np.zeros((61, 4, 3)), "mid_obj_pos": np.zeros((61, 4, 3)), "meta": {"event": {"kind": "没报", "step": 60}}}
    rec["state_obj_pos"][:, 0, 2] = z
    cases = []
    for shift in (1, -1, None, "没有"):
        m = np.zeros(61) if shift in (None, "没有") else np.roll(z, shift)
        m[:5] = 0
        rec["mid_obj_pos"][:, 0, 2] = m
        rec["state_obj_pos"][:, 0, 2] = 0 if shift == "没有" else z
        cases.append(yt.lifts(rec, {"arm": "pair"}))
    add("两个拿起来分开推：中间层晚一步、早一步、没认、两边都没有", [(c["真的"][0], c["认的"][0]) for c in cases] == [(20, 21), (20, 19), (20, None), (None, None)] and [c["真的"][1] for c in cases] == [40, 40, 40, None] and cases[0]["认的"][1] == 40 and cases[0]["真的"][2] == 1, cases)
    # 滑、藏
    def slid(cell, N=60, L=None, shut=None, let=None, wrong=lambda r: None):
        g = np.zeros(N)
        if shut:
            g[shut - 1:] = 1.0
        if let:
            g[let - 1:] = -1.0
        O, vec, i = np.zeros((N + 1, 4, 3)), np.array([0.01, -0.02]), 0 if cell == "reach" else 3
        O[:, 0, 2] = np.where(np.arange(N + 1) >= (L or 999), 0.05, 0.0)
        steps = [s for s in range(11, 21) if s <= N and (not shut or s <= shut)] if cell == "reach" else [s for s in range(L + 1, L + 11) if s <= N and (not let or s <= let)] if L else []
        flat = np.zeros((N + 1, 79))
        for s in range(1, N + 1):
            flat[s] = flat[s - 1]
            if s in steps:
                flat[s, 10 + 7 * i:12 + 7 * i] += vec / 10
        rec = {"action_cmd": np.c_[np.zeros((N, 6)), g], "state_obj_pos": O, "state_gripper_qpos": np.tile([0.01, -0.01], (N + 1, 1)), "flat": flat, "slide_step": np.array(steps, np.int16), "slide_on": np.isin(np.arange(1, N + 1), steps), "slide_before": flat[[s - 1 for s in steps]], "slide_after": flat[steps], "meta": {"slid": {"piece": [*(vec / 10), 0.0], "lift": L, "pieces": len(steps)}, "offset": vec.tolist(), "event": {"kind": "没报", "step": N}}}
        wrong(rec)
        return yt.slid_right(rec, {"cell": cell, "arm": "truth"}, vec.tolist())
    got = [slid("reach"), slid("reach", shut=14), slid("reach", shut=5), slid("slide", L=30, shut=25), slid("slide", L=30, shut=25, let=33)]
    add("去抓的路上滑：第 11～20 步十段；第 14 步合爪，那一步还滑，共 4 段；第 5 步就合过爪，一段都不滑。拿着走的照 X", got == [([], 10), ([], 4), ([], 0), ([], 10), ([], 3)], got)
    bad = [slid("reach", wrong=lambda r: r["slide_step"].__setitem__(0, 10))[0], slid("reach", wrong=lambda r: r["slide_after"].__setitem__((3, 31), 1.0))[0], slid("reach", wrong=lambda r: r["meta"].update(offset=[0.0, 0.0]))[0]]
    add("滑：步号早一步、滑的是盘子、向量不是登记的，都报", all(bad), [b[:1] for b in bad])
    # 关一第 4 样
    a = [0, *range(2, 62)]
    fed = lambda f, opened=None, T=60: yt.tails({"meta": {"event": {"step": T}, "opened": opened}, "eye_a": np.array(a), "bowl_why": np.array([f(m, 0) for m in range(61)]), "plate_why": np.array([f(m, 1) for m in range(61)])}, {})
    got = [fed(lost(11, 19)), fed(lost(11, 20)), fed(lost(11, 20, 1)), fed(lost(40, 60), 45), fed(lost(40, 60), 51), fed(lost(55, 60))]
    add("重放会不会停错：九份不停；十份第 21 步停；张过爪以后不查，正好第 50 步停、第 51 步才张爪的算停；一路上末尾最长连着几份另记，张了爪以后的不数", got == [(None, [9, 0]), ([21, "碗不见了"], [10, 0]), ([21, "盘子不见了"], [0, 10]), (None, [4, 0]), ([50, "碗不见了"], [10, 0]), (None, [5, 0])], got)
    # 判据的线
    C = lambda one=-4, two=-4, four=1: {"一": F(one), "二": F(two), "四": F(0, four)}
    good = dict(said=(460, 450), third=[(20_000, 20, 4), (20_000, 0, 0)], gone=[(0, 38), (0, 40)])
    V = lambda c=None, **kw: (lambda v: [v[k] for k in "一二三四五"])(yt.verdict(c or C(), **{**good, **kw}, num=num))
    got = [V(), V(C(-5)), V(C(two=-5)), V(C(four=2)), V(said=(474, 450)), V(said=(449, 449)), V(said=(0, 0)), V(third=[(20_000, 21, 4), (1, 0, 0)]), V(third=[(20_000, 5, 5), (1, 0, 0)]), V(third=[(0, 0, 0), (1, 0, 0)]), V(gone=[(0, 37), (0, 40)]), V(gone=[(0, 40), (1, 39)])]
    want = [[True] * 5, [False, True, True, True, True], [True, False, True, True, True], [True, True, True, False, True], [True, False, True, True, True], [True, False, True, True, True], [True, False, True, True, True], [True, True, False, True, True], [True, True, False, True, True], [True, True, False, True, True], [True] * 4 + [False], [True] * 4 + [False]]
    add("五条判据的线：碰线算没过；450/474 是 94.9%；449 局不够；一次没报算没过；20/20,000 正好过，21 不过；连着 5 张不过；一张都没有算没过；碗、盘子分开数，37 局、误报一局都不过", got == want, got)
    add("该走哪一步：只有五条都过才是候选", yt.verdict(C(), **good, num=num)["都过"] and "可以当三层演示的候选" in yt.verdict(C(), **good, num=num)["说"] and "不加局，不改线" in yt.verdict(C(-9), **good, num=num)["说"])
    # 关一的线
    def first(clear=99, far=(1000, 10), grip=(900, 1000), stops=1, late=(10, 1000), gap=0):
        """一百局喂真值的、五百对。far：碗对上了几张、超过几张；gap：完美的眼睛比真值少说对几局（前几个编号）。"""
        thing = lambda n, over, k: {"fits": n if k == 0 else 0, "over": over if k == 0 else 0, "row": 0}
        rows = [{"batch": "check", "arm": "fed", "cell": yt.CELLS[k // 20], "episode": 800 + k % 20, "clear": [k < clear, True], "bowl": thing(*far, k), "plate": thing(1000, 0, k), "stop": [30, "碗不见了"] if k < stops else None, "tail": [0, 1], **({"in hand": list(grip)} if k == 0 else {})} for k in range(100)]
        for c in yt.CELLS:
            for e in range(800, 900):
                for w in ("truth", "ideal"):
                    rows.append({"batch": "main", "arm": w, "cell": c, "episode": e, "start": e % 50, "placed": True, "right": not (w == "ideal" and e - 800 < gap)})
        return [ok for _, ok, _ in yt.gate_one(rows, late, num)]
    got = [first(), first(clear=98), first(far=(1000, 11)), first(far=(0, 0)), first(grip=(899, 1000)), first(grip=(0, 0)), first(stops=2), first(late=(11, 1000)), first(late=(0, 0)), first(gap=12)]
    want = [[True] * 6, [False] + [True] * 5, [True, False] + [True] * 4, [True, False] + [True] * 4, [True, True, False] + [True] * 3, [True, True, False] + [True] * 3, [True] * 3 + [False] + [True] * 2, [True] * 4 + [False, True], [True] * 4 + [False, True], [True] * 5 + [False]]
    add("关一六样的线：99 局、正好 1%、正好九成、停错 1 局、晚 1% 都过；再差一点就不过；一张都没有算没过；完美的眼睛少说对 12 个编号、五格都少，下界到 −5 以下，不过", got == want, got)
    # 开跑以前的两样
    run = run_script()
    rings, scores = np.arange(24, dtype=np.uint8).reshape(3, 2, 4), np.array([[1.0, 2.0], [np.nan, 1.0], [3.0, 4.0]])
    box = lambda n, w, v=5.0: [n, w, np.array([0, 0, v, v])]
    P_ = lambda r=rings, s=scores, found=(True, True), boxes=None: [{"rings": r, "scores": s, "found": list(found), "boxes": [[], *(boxes if boxes is not None else [box(50, "bowl"), box(120, "plate")])]}, {"rings": r, "scores": s, "found": [True, True], "boxes": [[]]}]
    use = lambda b, c: run.alike({"各算的一": P_(), "各算的二": b, "共用的": c})[0]
    got = [use(P_(), P_()), use(P_(), P_(s=np.nextafter(scores, 9))), use(P_(r=rings ^ 1), P_()), use(P_(), P_(found=(True, False))), use(P_(), P_(boxes=[box(50, "bowl")])), use(P_(), P_(boxes=[box(50, "bowl", np.nan), box(120, "plate")]))]
    add("编码共用：三遍逐位相同、都找到、两次只重开一样，才许用；分数差一个末位、各算的两遍自己不同、有一样没找到、少重开一次、框是空的，都不许", got == [True] + [False] * 5, got)
    q_ = lambda a, b, c=(): run.quiet_enough(a, b, list(c))[0]
    got = [q_([0.5] * 60, [2.9] * 50), q_([3.0] * 60, [0.1] * 50), q_([0.1] * 60, [0.1] * 30 + [9.0] * 20), q_([0.1] * 60, [0.1] * 49 + [9.0]), q_([0.1] * 60, [0.1] * 50, ["1, 别的, 9"])]
    add("计时作不作废：两段平均都不到 3 个核才算空；正好 3 不算；只有一秒忙不作废；显卡上有别的就作废", got == [True, False, False, True, False], got)
    # 跑完以后加的例外：报表里只许写死的那三个数两边不同，而且换成存下的以后一个都不差
    table_ = lambda far=3.5, spin=60.0, other=1.0: {"各支": {"盘子开局就挪 看图": {"盘子": {"差": {"最大": far}, "绕竖轴量出来的飘了": {"最大": spin}}}}, "看图五格": {"盘子": {"绕竖轴量出来的飘了": {"最大": spin}}, "别的": other}, "判": {"一": True}}
    mine, off_, gone_ = table_(), table_(3.51, 60.01), [["那一局", {}]]
    S = [run.settled(mine, {"数": a, "用存下的": b, "放行": c}) for a, b, c in ((table_(), None, []), (off_, table_(), gone_), (off_, table_(spin=60.01), gone_), (table_(3.51, 60.01, 1.01), table_(), gone_), (off_, table_(), []), (table_(other=1.01), table_(other=1.01), gone_))]
    add("放行的那三个数：都一样 → 没有放行；三个不同、换成存下的都不差 → 放行，两边的数都写；换了还差，或者另有一个不同，或者逐步那边没有放行 → 照旧不过", [len(a) for a, _, _ in S] == [0, 0, 2, 1, 3, 1] and [len(c) for *_, c in S[:2]] == [0, 3] and S[1][2][0][1:] == [3.5, 3.51], [(len(a), len(c)) for a, _, c in S])
    return out


def run_script():
    return script(OTHER.with_name("gen2_pair.py"))


# ======================================================================
# 故意弄错
# ======================================================================
def replays(rec, t, how=PLAIN, raw_rule=False):
    return ss.replay_differs(rec, how.replay(kit(t), rec, t, ss.SPEC, ss.CTL, how.Places(fake_places()), raw_rule=raw_rule))


def inspect_(rec, t, base, here=None, old=None, truth=None, replayed=True, how=PLAIN):
    """一份记录照正式的核法核 → 哪几条不过。"""
    x, num, bad = item(t), yt.rules(), set()
    hit = lambda name, got: bad.add(name) if got else None
    hit("齐全", yt.sourced(rec, x, PLAN))
    if not t["batch"].startswith("none"):
        hit("摆法", yt.placed_right(rec, x))
        hit("两个拿起来", yt.twice_right(rec, x))
        hit("收到的", yt.received(rec, x, fake_places())[0])
        hit("接触", yt.st.touched(rec)[0])
    else:
        hit("没动", yt.never_moved(rec, x))
    if here is not None:
        hit("只动了它", yt.only_moved(rec, x, here, num)[0])
    if t["cell"] in yd.AFTER:
        hit("滑", yt.slid_right(rec, x, yr.ag.vector(yd.located(t, base)["vector"]))[0])
    if old is not None:
        hit("老编号", yt.as_same(rec, old))
    if truth is not None:
        hit("喂真值", yt.st.as_twin(rec, truth))
    if t["arm"] in yd.EYED:
        hit("送过什么", yt.told_right(rec, x))
    if t["arm"] == yd.PAIR:
        hit("用眼睛", yt.uses_eye(rec, x)[0])
    if t["batch"] in yd.GONE:
        hit("藏", yt.hidden(rec, x, num))
    if replayed and t["arm"] in yd.BY_EYE and "given" in rec:
        hit("重放", replays(rec, t, how)[0])
    got = recounted(rec, x)
    return bad | ({f"复算（{'、'.join(got['bad'][:3])[:40]}）"} if got["bad"] else set())


def recounted(rec, x):
    """复算那份读文件：存一份给它。"""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / x["path"]
        p.parent.mkdir(parents=True)
        np.savez(p, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(rec["meta"])))
        return script(OTHER).job((tmp, (x["batch"], x["cell"], x["arm"], x["episode"])))


# 跑完以后加的例外：真跑里只有一局用到。假世界里的同一个编号走不到第 147 张，让它怎么都不合爪，走满 300 步
LET = ("moved", 837)
SEE = "        rows, rings, sec, every = self.link.see(rgb, depth, state)\n"
MOVE = lambda mm: f'{{"pos": [r["pos"][0] + {mm / 1000!r}, *r["pos"][1:]], "move": [r["move"][0] + {mm!r}, *r["move"][1:]]}}'      # 报的、平移都挪这么多毫米
INSIDE = MOVE(0.02) + ' | {"turn": [[r["turn"][0][0], r["turn"][0][1] + 1e-4, r["turn"][0][2]], *r["turn"][1:]], "fit": r["fit"] - 0.003, "three": [r["three"][0] - 0.003, *r["three"][1:]], "rounds": [r["rounds"][0] + 1, *r["rounds"][1:]]}'


def nudged(i, when, what):
    """眼睛报回来的第 i 样，在 when 那几张改成 what；存下的、中间层收到的都是改过的，所以只有“重新对一遍”那一项会不同。"""
    return build(run=twisted(yr, SEE, SEE + f"        rows = [r | {what} if i == {i} and {when} else r for i, r in enumerate(rows)]\n"))


@contextlib.contextmanager
def stubborn():
    """这里头每一局都怎么都不合爪，走满 300 步。"""
    global odd
    keep, odd = odd, lambda t: Sp(plan=ss.Plan(slick=True), bump=False, slip=False, touch=False, fussy=False, push=0.0, tip=0.0, trick=None)
    try:
        yield
    finally:
        odd = keep


def let_through(i, when, what, t, base):
    """改成那样的一局 → 哪几条抓住了。例外的那一局另看：放行的逐栏报出来了，换成存下的那一份和报表那边的一样、和自己重算的不一样。"""
    with stubborn():
        how = nudged(i, when, what)
        rec = one(t, base, how)[0]
        bad, got = inspect_(rec, t, base, how=how, here=one(yd.task(yd.MAIN, yd.HERE, yd.TRUTH, t["episode"]), base)[0] if t["cell"] == yd.MOVED else None), recounted(rec, item(t))
    if what == INSIDE and not bad:
        mine, close = yt.brief(rec, item(t))["plate"]["errs"], lambda a, b: np.abs(np.array(a) - b).max() < 1e-6
        right = set(got["let"]) == {f"plate_{k}" for k in ("pos", "move", "turn", "fit", "three", "rounds")} and {v["头一张"] for v in got["let"].values()} == {147} and close(got["kept"]["plate"]["errs"], mine) and not close(got["plate"]["errs"], mine)
        return set() if right else {"放行了，可是报出来的不对"}
    return bad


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
    T = lambda c, w, e, b=yd.MAIN: yd.task(b, c, w, e)
    add = lambda what, f, want: TODO.append((what, f, want))
    with tempfile.TemporaryDirectory() as base:
        for c in (yd.MUG, yd.MOVED):                                # 滑的向量从同编号的开局就挪·真值读：先备好登记的那一项
            for e in range(800, 840):
                p = Path(base) / f"main/steps/{c}_truth_ep{e:03d}.npz"
                p.parent.mkdir(parents=True, exist_ok=True)
                np.savez(p, meta=np.array(json.dumps({"placed": Ground(T(c, yd.TRUTH, e)).placed})))
        go = lambda t, how=PLAIN, **kw: one(t, base, how, **kw)[0]
        check = lambda rec, t, **kw: inspect_(rec, t, base, **kw)
        A, R_, S = T(yd.HERE, yd.PAIR, 801), T(yd.REACH, yd.PAIR, 801), T(yd.SLIDE, yd.PAIR, 801)
        I = T(yd.HERE, yd.IDEAL, 801)
        H_, D1, X1, D2, X2 = (T(yd.HERE, yd.PAIR, next(e for e in range(802, 840) if e % 17 == k and e % 40 != 20)) for k in (3, 11, 15, 13, 7))      # 圈到手上、碗看不见十三张、圈里混进手、盘子看不见、盘子圈到碗上
        B, M = T(yd.MUG, yd.TRUTH, 803), T(yd.MOVED, yd.TRUTH, 803)
        O = T(yd.MOVED, yd.TRUTH, 403, yd.OLD)
        for t in (A, R_, S, I, H_, D1, X1, D2, X2, B, M, T(yd.MUG, yd.PAIR, 804), T(yd.MOVED, yd.PAIR, 805), T(yd.REACH, yd.IDEAL, 806), T(yd.SLIDE, yd.IDEAL, 820), T(yd.HERE, yd.PAIR, 802, "gone_bowl"), T(yd.HERE, yd.PAIR, 802, "gone_plate"), T(yd.HERE, yd.PAIR, 800, "none_bowl"), T(yd.HERE, yd.PAIR, 800, "none_plate")):
            add(f"什么都没弄错（{t['batch']} {t['cell']} {t['arm']} {t['episode']}）：一条都不许响", lambda t=t: check(go(t), t, here=go(T(yd.HERE, yd.TRUTH, t["episode"])) if t["cell"] in (yd.MUG, yd.MOVED) else None), None)
        add("什么都没弄错（老编号和 X 的）：一条都不许响", lambda: check(go(O), O, old=go(O)), None)
        fed = T(yd.REACH, yd.FED, 803, yd.CHECK)
        add("什么都没弄错（喂真值的和真值那支）：一条都不许响", lambda: check(go(fed), fed, truth=go(T(yd.REACH, yd.TRUTH, 803))), None)
        runs = lambda *p: lambda: {"run": twisted(yr, *p)}          # 晚一点才改源码：在用到的那个进程里改
        form = lambda *p: lambda: {"form": twisted(pair, *p)}
        eye = lambda *p: lambda: {"seen": twisted(pair_look, *p)}

        def wrong(what, t, how, want, **kw):
            def f():
                bad = build(**how())
                return check(go(t, bad, **kw), t, how=bad)
            add(what, f, want)
        # 设计第 8 节第 10 条
        wrong("参考点没跟着转", A, form("self.model.o + t + R @ self.c", "self.model.o + t + self.c"), "复算")
        add("碗、盘子的参考点弄反", lambda: check(go(A, centres=fake_places()["c"][::-1]), A), "复算")
        wrong("手的点没去", X1, form("            inside |= ((u >= low) & (u <= high)).all(1)\n", "            pass\n"), "复算")
        wrong("手的位姿用了下一张的", X1, runs("self.link.see(rgb, depth, state)", 'self.link.see(rgb, depth, state | {"eef_pos": state["eef_pos"] + [0.0, 0.0, 0.005]})'), "复算")
        add("什么都没弄错（碗慢慢歪到 70 度，翻出没见过的一面）：一条都不许响", lambda: turned_over(pair), None)
        add("没见过的没扣", lambda: turned_over(form("return hit / int((~unseen).sum()) if", "return hit / len(q) if")()["form"]), "复算")
        add("圈外的也当没见过的扣了", lambda: turned_over(form("ok & (far >= NEAR ** 2) & behind", "~ok | (far >= NEAR ** 2) & behind")()["form"]), "复算")
        wrong("补的时候搬了盘子", S, runs("if i == 0 and self.held():", "if self.held():"), "复算")
        wrong("张爪以后还在搬", A, runs("c <= self.n - 1 and not self.opened", "c <= self.n - 1"), "复算")
        wrong("搬的时候从错的那一张算起", A, runs('self.hands[x["of"]]', 'self.hands[max(x["of"] - 1, 0)]'), "复算")
        wrong("转角没去掉", A, runs("times(tilt(axis), self.places.Q0[i])", "times(times(tilt(axis), [0.0, 0.0, 0.1, 0.995]), self.places.Q0[i])"), "复算")
        wrong("别的东西漏了真值", A, runs(" | {k: v.copy() for k, v in self.places.old.items()}", ' | {k: v.copy() for k, v in self.places.old.items() if k != "site_pos"}'), "收到的")
        wrong("奶酪漏了真值", A, runs("        self.plain = {\"obj_pos\": plain}\n", "        out[\"obj_pos\"][1] = state[\"obj_pos\"][1]\n        self.plain = {\"obj_pos\": plain}\n"), "收到的")
        wrong("完美的眼睛读了真的开度", I, runs(" | {k: v.copy() for k, v in self.places.old.items()}", ' | {k: v.copy() for k, v in self.places.old.items() if k != "fixture_qpos"}'), "收到的")
        wrong("规则乙看了手补过的碗", A, runs('self.plain = {"obj_pos": plain}', 'self.plain = {"obj_pos": out["obj_pos"]}'), "复算")
        wrong("补和停用了场景认的拿起来", A, runs("feed.lifted = lambda: mid.changed", "feed.lifted = lambda: getattr(env, 'lift', None)"), "复算")
        add("滑盘子用了中间层认的拿起来", lambda: check(go(S, late=1), S), "滑")
        # 另加几种
        wrong("模板用了第 1 张", A, form("        if n == 0:\n", "        if n <= 1:\n"), "复算")
        jump = [egg(), dirty(egg((10, 0, 0))), egg()]              # 挪了 10 毫米，圈里另有一多半是别的东西：自己试出来挪了，可是不到六成，没对上
        add("什么都没弄错（圈里混进一多半别的，没对上）：一条都不许响", lambda: turned_over(pair, jump), None)
        add("没对上也改了位置", lambda: turned_over(form("        if kind == FIT:\n            self.keep(t, R, pose)\n        return", "        self.keep(t, R, pose)\n        return")()["form"], jump), "复算")
        wrong("不试跟着手动的", D1, form("if best[2] < GOOD:", "if False:"), "复算")
        wrong("见过最大的算了没去手的", X1, eye("count, area = len(points), float((np.asarray(depth)[m]", "count, area = len(points), float((np.asarray(depth)[ring]"), "复算")
        wrong("碗找到了，盘子也跟着重新起步", D1, eye("            if due[i]:\n", "            if any(due):\n"), "复算")
        wrong("早到一步", A, runs('self.reports[self.k + 1]["a"] <= n:', 'self.reports[self.k + 1]["a"] <= n + 1:'), "复算")
        wrong("晚到一步", A, runs('self.reports[self.k + 1]["a"] <= n:', 'self.reports[self.k + 1]["a"] < n:'), "复算")
        wrong("找的那张只算了平常的", D1, runs('self.clock.take(any(r["looked"] for r in rows))', "self.clock.take(False)"), "复算")
        wrong("没了要数十一份", T(yd.HERE, yd.PAIR, 802, "gone_bowl"), runs("if many >= sd.LOST]", "if many > sd.LOST + 1]"), "复算")
        wrong("停的时候张了爪", A, runs("gripper=0.0)", "gripper=-1.0)"), "复算")
        wrong("规则乙读了换以前的状态", A, runs('judged = lambda: raw["state"] if raw_rule else feed.plain', 'judged = lambda: raw["state"]'), "重放")
        wrong("谓词漏进规则乙", A, runs("mid.grip, *feed.fresh), name_emb", 'mid.grip, *feed.fresh) or hasattr(env, "judge") and env.judge.rows[-1][0], name_emb'), "复算")
        wrong("喂真值的其实喂了看到的", fed, runs("        if not self.by_eye:\n            self.plain = state\n            return state\n", "        if not self.by_eye:\n            self.plain = state\n            out = {k: np.array(v) for k, v in state.items()}\n            if self.reports:\n                out[\"obj_pos\"][0] = self.reports[self.k][\"things\"][0][\"pos\"]\n            return out\n"), "收到的")
        add("报完没停", lambda: check(ss.cut(go(A)), A), "齐全")
        add("编号错位", lambda: check(go(T(yd.HERE, yd.PAIR, 802), meta={"file": A["file"]}), A), "齐全")
        add("读错了对照", lambda: check(go(O), O, old=go(T(yd.HERE, yd.TRUTH, 403, yd.OLD))), "老编号")
        add("碗挪了，奶酪也跟着挪了", lambda: check(poke(go(B), lambda r: r["state_obj_pos"].__setitem__((0, 1, 0), 0.5)), B, here=go(T(yd.HERE, yd.TRUTH, 803))), "只动了它")
        # 改记录
        flip = lambda k, i, v: (lambda r: r[k].__setitem__(i, v))
        bump = lambda k, i, v: (lambda r: r[k].__setitem__(i, r[k][i] + v))
        G1, G2 = T(yd.HERE, yd.PAIR, 802, "gone_bowl"), T(yd.HERE, yd.PAIR, 802, "gone_plate")
        for what, t, f, want in (("实发的命令差 1e-6", A, bump("action_cmd", (20, 0), 1e-6), "复算"), ("到手步改了一张", A, flip("eye_a", 9, 11), "复算"), ("碗的状态改了一张", A, lambda r: (r["bowl_why"].__setitem__(9, 4), r["bowl_fresh"].__setitem__(9, False)), "复算"), ("盘子的圈少了一个字节", A, lambda r: r["plate_ring"].__setitem__((3, int(np.flatnonzero(r["plate_ring"][3])[90])), 0), "复算"), ("碗的位置差了 0.002 毫米", A, bump("bowl_pos", (9, 0), 2e-6), "复算"), ("起点改了一张", A, flip("bowl_start", 9, 2), "复算"), ("去掉几个点改了一张", A, flip("bowl_gone", 9, 77), "复算"), ("送给眼睛的手差一点", A, bump("eye_hand", (9, 0), 1e-4), "齐全"),
                                 ("补没补改了一步", A, flip("hand_held", 9, True), "复算"), ("规则乙看的那一份改了", A, bump("mid_plain", (9, 0, 0), 1e-5), "复算"), ("场景认的拿起来差一步", A, lambda r: r["meta"].update(lift=r["meta"]["lift"] + 1), "两个拿起来"), ("中间层认的张爪差一步", A, lambda r: r["meta"].update(opened=r["meta"]["opened"] + 1), "两个拿起来"), ("裁判的手掌改了一步", A, flip("judge", (40, 3), True), "接触"), ("老编号的盘子差一个末位", O, lambda r: r["flat"].__setitem__((9, 31), np.nextafter(r["flat"][9, 31], 9)), "老编号"),
                                 ("眼睛的进程里有 MuJoCo", A, lambda r: r["meta"]["last"].update(barred=["mujoco"]), "送过什么"), ("另送了真盘子给眼睛", A, lambda r: r["meta"]["sent"].update({"see depth plate rgb": 1}), "送过什么"), ("编码共用和定下来的不一样", A, lambda r: r["meta"]["eye"].update(share=True), "齐全"), ("提交不对", A, lambda r: r["meta"].update(git_commit="别的"), "齐全"), ("报的时候写的不是对上了", A, lambda r: r["meta"]["event"].update(state=["对上了", "没对上"]), "用眼睛"),
                                 ("碗藏晚了一步", G1, lambda r: r["slide_step"].__setitem__(0, 12), "藏"), ("盘子藏了以后画面里还有", G2, flip("plate_truth", (-1, 0), 1), "藏"), ("镜像的设施摆错了", A, flip("mirror_pos", (0, 0), 9.0), "齐全"), ("滑的向量不是那一局的", R_, lambda r: r["meta"]["slid"]["piece"].__setitem__(0, 0.0), "滑"), ("少滑了一段", R_, lambda r: r.update(slide_step=r["slide_step"][:-1]), "滑"), ("碗挪的方向取了盘子那一行", B, lambda r: r["meta"]["placed"]["tries"][0].update(angle=yd.angles(yd.MOVED, 803)[0]), "摆法")):
            add(f"改记录：{what}", lambda t=t, f=f: check(poke(go(t), f), t, old=go(t) if t["batch"] == yd.OLD else None, replayed=False), want)
        add("重放抓得住：故意让规则乙读原状态里的（乱码）", lambda: {"重放"} if replays(go(A), A, raw_rule=True)[1] else set(), "重放")
        add("只看一样对上就报（盘子正好在要报的时候看不见）", lambda: one_is_enough(), "早报了")
        # 跑完以后加的例外：只放行 837 号的盘子从第 147 张起，那几栏差不多的；差一点就照旧抓住
        L, N_ = T(LET[0], yd.PAIR, LET[1]), "n >= 147 and r['why'] == 0"
        add("什么都没弄错（放行的那一局：盘子从第 147 张起那六栏都差一点，没过线）：一条都不许响，逐栏报出来", lambda: let_through(1, N_, INSIDE, L, base), None)
        for what, i, when, f, t, want in (("碗从第 147 张起差 0.002 毫米", 0, N_, MOVE(0.002), L, "复算（bowl_pos"), ("盘子第 146 张差 0.002 毫米", 1, "n == 146", MOVE(0.002), L, "复算（plate_pos"), ("盘子从第 100 张到第 146 张差 0.002 毫米", 1, "100 <= n < 147", MOVE(0.002), L, "复算（plate_pos"),
                                          ("别的编号，盘子从第 147 张起差 0.002 毫米", 1, N_, MOVE(0.002), T(yd.MOVED, yd.PAIR, 838), "复算（plate_pos"), ("同编号别的格，盘子从第 147 张起差 0.002 毫米", 1, N_, MOVE(0.002), T(yd.HERE, yd.PAIR, 837), "复算（plate_pos"),
                                          ("盘子从第 147 张起差 0.06 毫米，过线了", 1, N_, MOVE(0.06), L, "复算（plate_pos"), ("盘子的转角差得过线了", 1, N_, '{"turn": [[r["turn"][0][0], r["turn"][0][1] + 6e-4, r["turn"][0][2]], *r["turn"][1:]]}', L, "复算（plate_turn"), ("盘子对得上几成差 0.02，过线了", 1, N_, '{"fit": r["fit"] - 0.02}', L, "复算（plate_fit"),
                                          ("盘子的起点改了一张", 1, "n == 150", '{"start": 1}', L, "复算（plate_start"), ("盘子的状态改了一张", 1, "n == 150", '{"why": 4, "fresh": False}', L, "复算（plate_why"), ("盘子看见的那些的平均差 0.002 毫米", 1, N_, '{"spot": [r["spot"][0] + 2e-6, *r["spot"][1:]]}', L, "复算（plate_spot")):
            add(f"例外没有放宽别处：837 号，{what}" if t is L else f"例外没有放宽别处：{what}", lambda i=i, when=when, f=f, t=t: let_through(i, when, f, t, base), want)
        with get_context("fork").Pool(n_jobs) as pool:
            return pool.map(tried, range(len(TODO)), chunksize=1)


def dirty(shot):
    """圈里另混进一块别的东西，和原来的一样多。"""
    ring, depth = (np.array(v) for v in shot)
    ring[:60, :int(ring.sum() / 54)] = True
    depth[:60, :60] = np.where(depth[:60, :60] > 0, depth[:60, :60], 1.0)
    return ring, depth


class Slides(Glass):
    """写好的一串画面：第几张给第几个。"""

    def __init__(self, shots):
        self.shots, self.n, self.scene, self.pose = shots, -1, Sp(fixture_placement=lambda: ss.FIXED), ps.POSE

    def shoot(self, flat):
        self.n += 1
        (ring, depth), (dish, deep) = self.shots[self.n]
        return np.zeros((512, 512, 3), np.uint8), np.where(ring, depth, deep).astype(np.float32), [ring, dish & ~ring], np.zeros((2, 3))


def turned_over(form, eggs=None):
    """碗每张歪 5 度，一直歪到 70 度（或者照给的一串），盘子不动，手在远处；对形状用 form 那一份 → 复算那份抓住了没有。"""
    shots = [(v, xs.view()) for v in eggs or [egg((0, 0, 0), (0, v, 0)) for v in range(0, 71, 5)]]
    glass = Slides(shots)

    class Told:
        def __init__(self, i):
            self.i = i

        def start(self, box=None):
            pass

        def follow(self, rgb):
            a, b = shots[glass.n][0][0], shots[glass.n][1][0]
            return (b & ~a if self.i else a), 5.0
    fake = Fake(build(form=form).Eye)
    fake.eye.trackers = [Told(0), Told(1)]
    fake.eye.finder = lambda rgb, names, target: look.best([[n, 0.8, [0, 0, 9, 9]] for n in yd.NAMES], target)
    eyes = yr.Eyes(glass, fake, fake_places()["c"])
    eyes.begin(Sp(), yd.task(yd.TIME, yd.HERE, yd.PAIR, 800))
    for n in range(len(shots)):
        eyes.look(n, None, {"eef_pos": AFAR[0], "eef_quat": np.array([1.0, 0, 0, 0]), "gripper_qpos": np.array(AFAR[2])})
    z, other = eyes.arrays()[0], script(OTHER)
    bad = other.eyes_differ(z, *other.eyes(z))
    return {f"复算（{'、'.join(bad[:3])}）"} if bad else set()


def one_is_enough():
    """写好的一串：满 12 步那一刻盘子没对上。改成只看一样，就会早报；没改的等到盘子又对上。"""
    on = lambda n: ON if n >= 40 else LOW + [0, 0, 0.05 if n >= 20 else 0.0]
    args = (lambda n: 1.0 if 5 <= n < 40 else -1.0, on)
    kinds = lambda m, j: 4 if j == 1 and 50 <= m <= 55 else 0
    right = acted(*args, kinds=kinds)["event"]["step"]
    bad = twisted(yr, 'all(x["kind"] == FIT for x in self.reports[self.k]["things"])', 'any(x["kind"] == FIT for x in self.reports[self.k]["things"])')
    keep, yr.Feed = yr.Feed, bad.Feed
    try:
        early = acted(*args, kinds=kinds)["event"]["step"]
    finally:
        yr.Feed = keep
    return {"早报了"} if early == 54 < right == 57 else set()


# ======================================================================
# 假批次：照登记的清单从头走
# ======================================================================
def fake_one(base, commit, old_root, t):
    rec, rgb = one(t, base, meta=ss.stamp(commit))
    p = Path(base) / yd.path(t)
    ss.save(p, rec)
    if rgb is not None:
        (p.parent.parent / "full").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p.parent.parent / "full" / p.name, rgb=rgb)
    if t["batch"] == yd.OLD:
        ss.save(Path(old_root) / p.name, rec)
    return len(rec["flat"])


def whole_batch(run, tables, n_jobs=14):
    """run：入口脚本那个模块。→ [(项, 过没有, 说明)]。"""
    names = ("BASE", "TABLES", "sealed", "golden_same", "weights", "before_run", "redrawn", "replayed", "old_path", "places_item", "recount", "only_checks")
    keep, out, clean, commit = {k: getattr(run, k) for k in names}, [], run.batch.need_clean, "假" * 40
    with tempfile.TemporaryDirectory() as tmp:
        base, old = Path(tmp) / "pair", Path(tmp) / "old"
        try:
            run.BASE, run.TABLES, run.sealed, run.golden_same, run.weights, run.before_run, run.batch.need_clean = base, tables, lambda: ([], 1691), lambda: (True, "假的"), lambda: [], lambda *a, **k: [], lambda: None
            run.redrawn, run.old_path, run.places_item = lambda: ("假的重画", True, "假的"), lambda p: str(old / Path(p).name) if str(p).startswith(yt.X_OUT) else p, lambda said: ["假的三张表", True, ""]
            run.only_checks = lambda commit: []
            run.replayed = lambda arms=(yd.PAIR, yd.IDEAL): run.replay_items([(yd.path(t), t["arm"], *both_ways(base, t)) for w in arms for t in run.fifty(w)[::5]] * 5)
            t0 = time.time()
            for b in yd.BATCHES:
                (base / b).mkdir(parents=True)
                (base / b / "plan.json").write_text(json.dumps({"batch": b, "commit": commit, "ckpt_sha256": "假的模型", "ema": "假的", "share": False, "tasks": yd.tasks(b)}))
                (base / b / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 1, "group": "eye", "card before": [], "card most": 0}) + "\n")
            (base / "time/busy.json").write_text(json.dumps({"空": True}))
            (base / "logs").mkdir()
            (base / "logs/share.json").write_text(json.dumps({"use": False, "commit": commit, "items": [["假的", True, ""]], "MB": {"各算的一": [1, 2]}, "一张几毫秒": {"各算的一": [1, 2]}}))
            steps = []
            with Pool(n_jobs) as pool:                              # 开局就挪的真值先跑：滑的向量从它读
                for jobs in (yd.part("offsets")[1], [t for p in yd.PARTS if p != "offsets" for t in yd.part(p)[1]]):
                    steps += pool.map(partial(fake_one, base, commit, old), jobs, chunksize=2)
            (base / "synth").mkdir()
            (base / "synth/report.json").write_text(json.dumps({"passed": True, "commit": commit, "items": [], "mutants": 0}))
            said = io.StringIO()

            def quiet(f):
                said.seek(0)
                said.truncate()
                with contextlib.redirect_stdout(said):
                    return f()
            lines = lambda: [x for x in said.getvalue().splitlines() if "**不通过**" in x or x.startswith("- ") or "没过" in x]
            for path in base.glob("time/steps/*.npz"):              # 估快慢要读的秒数
                ss.save(path, poke(yt.load(path), lambda r: r["meta"].update(seconds=5.0)))
            ok = True
            for name, f in (("老编号、计时先核", run.gate_old), ("关一：先核，再判六样", run.gate_one)):
                ok = quiet(lambda f=f: f(n_jobs)) and ok
                out.append((f"假批次：{name}，过了", ok, "；".join(lines()[:4]) or "全过"))
            shown = said.getvalue()
            out.append(("假批次：关一只印过没过，不露数", "两样开局都看清" in shown and not any(w in shown for w in ("看清\"", "超过\"", "diff", "停错\"")), ""))
            kept = []
            run.recount = lambda X=None: (kept.clear(), kept.append(keep["recount"](X)))[1] or kept[0]
            ok = quiet(lambda: run.verify(n_jobs)) and ok
            R = json.loads((base / "report/report.json").read_text())["R"] if (base / "report/report.json").exists() else {}
            out.append((f"假批次：照登记的清单 {len(steps):,} 局、{sum(steps):,} 帧从头走完，核对全过，出了报表", ok, f"{time.time() - t0:.0f} 秒；{R.get('判')}" if ok else "；".join(lines()[:6])))
            if R:
                A, E = R["各支"], R["看图五格"]
                kinds = {k for v in A.values() for k, n in v["没说对"].items() if n}
                out.append(("假批次里各种情形都有：没说对的几类；没对上、重找、找到；三个起点里跟着手动的；补过；碰倒；误停", kinds >= {"误停", "没放成", "没报", "报早了", "停住以后又不成立了", "手还碰着"} and all(sum(v["状态"].values()) > v["状态"]["对上了"] for v in (E["碗"], E["盘子"])) and E["碗"]["按名字重找"][1] > 0 and E["碗"]["用了哪个起点"]["跟着手动"] > 0 and E["手上的碗"]["拿在手里"]["个"] > 0 and sum(v["碰倒别的"] for v in A.values()) > 0, f"{'、'.join(sorted(kinds))}；碗 {E['碗']['状态']}，起点 {E['碗']['用了哪个起点']}，重找 {E['碗']['按名字重找']}"))
                shutil.move(base / "report", base / "kept")

            def broken(what, do, undo, want, fresh=False):
                """fresh：复算也重新走一遍；不然用上面那一次的，这几样和它无关。"""
                run.recount = keep["recount"] if fresh else lambda X=None: kept[0]
                do()
                try:
                    passed = quiet(lambda: run.verify(n_jobs))
                    hit = [x for x in said.getvalue().splitlines() if "**不通过**" in x]
                    out.append((f"弄坏假批次：{what} → 停，不写报表", not passed and any(want in h for h in hit) and not (base / "report").exists(), "；".join(h.split("|")[1].strip()[:34] for h in hit)))
                finally:
                    undo()
            at = lambda n: base / f"main/steps/{n}.npz"
            if R:                                                   # 跑完以后加的例外：那一局第 150 张差 0.0015 毫米，照样走完，报表里写明
                one_, was_ = at("moved_pair_ep837"), base / "was.npz"
                one_.rename(was_)
                try:
                    with stubborn():
                        ss.save(one_, one(yd.task(yd.MAIN, *LET[:1], yd.PAIR, LET[1]), base, nudged(1, "n == 150", MOVE(0.0015)), meta=ss.stamp(commit))[0])
                    run.recount = keep["recount"]
                    ok = quiet(lambda: run.verify(n_jobs))
                    page = (base / "report/report.md").read_text() if ok else ""
                    out.append(("假批次：放行的那一局盘子第 150 张差 0.0015 毫米 → 核对照样过，报表里写着放行了哪一局、哪一栏、差多少", ok and "放行了 main/steps/moved_pair_ep837.npz：plate_pos 1 张（头一张 150，最多差 0.0015 毫米" in page, "；".join(lines()[:4])))
                    shutil.rmtree(base / "report", ignore_errors=True)
                finally:
                    was_.replace(one_)
            a, b, c, d, away = at("moved_ideal_ep833"), at("here_pair_ep840"), at("here_pair_ep841"), at("here_pair_ep850"), base / "away.npz"
            if R:
                broken("少一局", lambda: a.rename(away), lambda: away.rename(a), "齐全")
                broken("两局换了名字", lambda: (b.rename(away), c.rename(b), away.rename(c)), lambda: (b.rename(away), c.rename(b), away.rename(c)), "齐全")

                def tamper():
                    shutil.copy(d, away)
                    ss.save(d, poke(yt.load(d), lambda r: r["judge"].__setitem__((slice(None), 0), True)))
                broken("裁判的谓词改成一直成立，报表和复算都会跟着变，接触、逐步都对", tamper, lambda: shutil.move(away, d), "谓词", fresh=True)
                was = yt.brief
                broken("报表那边第三条只算了水平的", lambda: setattr(yt, "brief", twisted(yt, 'off = np.array([solid_mm(rec[f"{w}_pos"][n], real[n]) for n in span])', 'off = np.array([flat_mm(rec[f"{w}_pos"][n], real[n]) for n in span])').brief), lambda: setattr(yt, "brief", was), "重算报表")
                # 关一没过停下的那一条路：看图那五百局那时候还没有跑
                (base / "later").mkdir()
                for p in list((base / "main/steps").glob("*_pair_*.npz")):
                    p.rename(base / "later" / p.name)
                run.recount = keep["recount"]
                g = json.loads((base / "gate_one.json").read_text())
                (base / "gate_one.json").write_text(json.dumps(g | {"passed": False}))
                ok = quiet(lambda: run.stopped(n_jobs))
                page = (base / "report/report.md").read_text() if ok else ""
                out.append(("假批次：关一没过停下的那条路，已经跑了的核完，六样的数和分母写出来，五条写未评", ok and "未评" in page and "没过" in page and "看清" in page, "；".join(lines()[:4])))
        finally:
            run.batch.need_clean = clean
            for k, v in keep.items():
                setattr(run, k, v)
    return out


def both_ways(base, t):
    rec = yt.load(Path(base) / yd.path(t))
    return replays(rec, t)[0], replays(rec, t, raw_rule=True)[1] if t["arm"] == yd.PAIR else 0


def main(out=None, run=None):
    """合成检查。给了 out、run（入口脚本）就连假批次一起走，写 report.json；不给就只走前两样，打印。"""
    t0 = time.time()
    with pretend() as tables:
        hand, wrong = by_hand(), faults()
        items = [(f"手算 · {a}", b, c) for a, b, c in hand] + [(f"故意弄错 · {a}", c, b) for a, b, c in wrong] + (whole_batch(run, tables) if run else [])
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
