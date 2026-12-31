"""照眼睛走（W）的合成检查：不开仿真，不载入看图模型和策略。三样：
  手算例    高度只看变化、钟、相容的两边、规则乙断了从头数、第 300 步报、不在了 9 份 10 份、第 0 张不新鲜、说对的分类、五条判据的线
  故意弄错  设计第 8 节第 9 条的每一种，另加几种：改源码（一次只改一处）、改存下的记录；记下是哪一条抓住的，跑到报错的不算抓住
  假批次    照登记的清单从头走一遍：假世界里手照那套数走、会抓会放，画面借 V 的假画面、假眼睛，策略是写好的；核对、重放、复算、报表全过，再弄坏几样都要停下
走的是真的 play、Feed、Rule、Swap、P 的 Follow、N 的 Walk、中间层、V 的 Eye 和管道格式。
"""
import contextlib
import io
import json
import shutil
import tempfile
import time
from fractions import Fraction
from functools import partial
from multiprocessing import Pool, get_context
from pathlib import Path
from types import SimpleNamespace as Sp

import numpy as np

from cerebel.evaluation import again as ag
from cerebel.evaluation import plate_synth as ps
from cerebel.evaluation import see as se
from cerebel.evaluation import see_design as sd
from cerebel.evaluation import see_stats as st
from cerebel.evaluation.align_synth import kit_of
from cerebel.evaluation.pause_synth import TEXTS
from cerebel.perception import still as sl
from cerebel.protocols import ControlSpec, StateSpec

OTHER = Path(__file__).resolve().parents[3] / "scripts/gen2_see_recount.py"
SPEC = StateSpec(objects=("akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"), sites=tuple(f"s{i}" for i in range(7)), joints=tuple("abcd"), joint_kinds=("slide",) * 4, base_pos=(0.0, 0.0, 0.0), base_quat=(0.0, 0.0, 0.0, 1.0), tcp_offset=(0.0, 0.0, 0.0, 1.0))
CTL = ControlSpec(kind="eef_delta", dim=7, pos_scale=0.05, rot_scale=0.5, hz=20.0, limit=1.0)
TEXT = TEXTS[9]
BOWL0, PLATE0 = np.array([-0.09076, -0.00009, 0.8981585]), np.array([0.04857, -0.01922, sd.Z])
UP = 0.0067                                                         # 碗放在盘子上，原点高多少
FIXED = {"柜子": ((0.0, -0.2, 0.9), (1.0, 0.0, 0.0, 0.0)), "炉子": ((-0.4, 0.2, 0.9), (1.0, 0.0, 0.0, 0.0))}
script = ps.script
twisted = ps.twisted


# ======================================================================
# 假世界、写好的策略
# ======================================================================
class Plan:
    """照喂给它的样子走：找碗、合爪、提起来、送到盘子上、张爪。miss：放偏几米；fidget：放下以后隔一阵又合爪；slick：怎么都不合爪。"""

    def __init__(self, miss=0.0, fidget=False, slick=False):
        self.miss, self.fidget, self.slick = miss, fidget, slick

    def predict_action(self, obs, generator=None):
        import torch
        torch.randn(4, generator=generator)
        hand, gap = obs["proprio"][0, -1, :3].numpy().astype(float), float(obs["proprio"][0, -1, -2] - obs["proprio"][0, -1, -1])
        bowl, plate = (obs["objects"][0, -1, i, :3].numpy().astype(float) for i in (0, 3))
        goal = plate + [self.miss, 0, 0]
        held, home = gap < 0.03, np.hypot(*(bowl - goal)[:2]) < 0.02 and bowl[2] < plate[2] + 0.02
        claw = np.full(8, -1.0)
        if held and bowl[2] < plate[2] + 0.08 and np.hypot(*(bowl - goal)[:2]) > 0.05:
            to, claw = hand + [0, 0, 0.1], np.full(8, 1.0)          # 先直着提起来
        elif held and np.hypot(*(bowl - goal)[:2]) > 0.012:
            to, claw = np.r_[hand[:2] + (goal - bowl)[:2], 1.05], np.full(8, 1.0)
        elif held and bowl[2] > plate[2] + 0.02:
            to, claw = np.r_[hand[:2] + (goal - bowl)[:2], hand[2] - (bowl[2] - plate[2] - UP)], np.full(8, 1.0)
        elif held:
            to = hand
        elif home:
            to = hand + [0, 0, 0.1]
            if self.fidget:
                claw = np.array([-1, -1, -1, 1, 1, -1, -1, -1.0])
        elif np.hypot(*(hand - bowl)[:2]) > 0.008:
            to = np.r_[bowl[:2], bowl[2] + 0.08]
        elif hand[2] > bowl[2] + 0.012:
            to = bowl
        else:
            to, claw = hand, np.full(8, -1.0 if self.slick else 1.0)
        out, left = np.zeros((8, 7)), to - hand
        for i in range(8):
            c = np.clip(left / 0.0135, -1, 1)
            out[i, :3], left = c, left - 0.0135 * c
        out[:, 6] = claw
        return {"action": torch.tensor(out[None], dtype=torch.float32)}


def odd(t):
    """这个编号有什么特别：各种情形都有，几支共用；只有几样看是哪一支。"""
    e, w = t["episode"], t["arm"]
    return Sp(plan=Plan(miss=0.024 + 0.001 * (e % 12) if e % 13 == 3 else 0.0, fidget=e % 19 == 4, slick=e % 40 == 20), bump=(e + 7 * len(w)) % 41 == 5, slip=e % 31 == 6, touch=(e + len(w)) % 37 == 7, fussy=e % 23 == 9, push=0.022 if e % 11 == 5 else 0.0)


class Ground:
    """假的真跑：接口和 see.Real 一样。手照那套数走，爪子合上就抓住够得着的碗，张开就放下。"""

    def __init__(self, t, eyes=None):
        self.t, self.eyes, self.odd, self.n = t, eyes, odd(t), 0
        r = np.random.default_rng([3, t["episode"] % 50])
        self.bowl, self.plate = BOWL0 + [*r.uniform(-0.012, 0.012, 2), 0], PLATE0 + [*r.uniform(-0.006, 0.006, 2), 0]
        self.vec = np.zeros(3)
        if t["cell"] == sd.MOVED:
            a = 2 * np.pi * r.random()
            self.plate = self.plate + [0.05 * np.cos(a), 0.05 * np.sin(a), 0]
        if t["vector"]:
            self.vec = np.r_[ag.vector(t["vector"]), 0.0]
        self.hand, self.v, self.lag, self.gap, self.lift = np.array([-0.2, 0.02, 1.08]), np.zeros(3), None, 0.08, None
        self.cheese, self.bottle, self.down = np.array([-0.05, 0.13, 0.9]), np.array([-0.2, -0.05, 0.9]), None
        self.rows, self.slides, self.judge = {}, [], Sp(rows=[])

    # ---------------- 状态 ----------------
    def flat(self):
        f = np.zeros(79)
        f[0], f[1:4] = self.n * 0.05, self.hand
        for i, p in enumerate((self.bowl, self.cheese, self.bottle, self.plate)):
            f[10 + 7 * i:17 + 7 * i] = (*p, 1.0, 0.0, 0.0, 0.0)
        return f

    def state(self):
        return {"obj_pos": np.array([self.bowl, self.cheese, self.bottle, self.plate]), "obj_quat": np.tile([0.0, 0.0, 0.0, 1.0], (4, 1)), "site_pos": np.zeros((7, 3)), "fixture_qpos": np.zeros(4), "eef_pos": self.hand.copy(), "eef_quat": np.array([1.0, 0.0, 0.0, 0.0]), "gripper_qpos": np.array([self.gap / 2, -self.gap / 2])}

    def keep(self, state):
        for k, v in state.items():
            self.rows.setdefault(f"state_{k}", []).append(v)
        self.rows.setdefault("flat", []).append(self.flat())

    def start(self):
        if self.t["batch"] == sd.NONE:
            self.plate = np.array(sd.UNDER)
        s = self.state()
        self.keep(s)
        if self.eyes:
            self.eyes.begin(self, self.t)
        return s

    # ---------------- 走一步 ----------------
    def slide(self, s):
        if self.lift is None:
            return
        cut = self.t["batch"] == sd.GONE and s == self.lift + 1
        if cut or self.t["vector"] and self.lift < s <= self.lift + 10 and self.down is None:
            a = self.flat()
            self.plate = np.array(sd.UNDER) if cut else self.plate + self.vec / 10
            self.slides.append((s, a, self.flat()))

    def step(self, cmd, held, action, fresh):
        s = self.n + 1
        self.slide(s)
        self.v = 0.6 * self.v + 0.4 * 0.0135 * np.clip(cmd[:3], -1, 1)
        self.hand, self.n = self.hand + self.v, s
        if cmd[6] > 0 and self.lag is None and np.linalg.norm(self.bowl - self.hand) < 0.02:
            self.lag = self.bowl - self.hand
        if cmd[6] < 0 and self.lag is not None:
            self.lag, self.down = None, s
            on = np.hypot(*(self.bowl - self.plate)[:2]) < 0.06
            if on:
                self.plate = self.plate + [0, self.odd.push, 0]
                self.bowl = self.bowl + [0, self.odd.push, 0]
            self.bowl = np.r_[self.bowl[:2], self.plate[2] + UP if on else BOWL0[2]]
        if cmd[6]:
            self.gap = 0.02 if cmd[6] > 0 else 0.08
        if self.lag is not None:
            self.bowl = self.hand + self.lag
        elif held > 5 and self.odd.slip and self.down is not None:
            self.bowl = self.bowl + [0.004, 0, 0]
        if self.odd.bump and s == 30:
            self.bottle = self.bottle + [0.03, 0, 0]
        if self.lift is None and self.lag is not None and self.bowl[2] - self.rows["state_obj_pos"][0][0, 2] > 0.03 and cmd[6] > 0:
            self.lift = s
        won = not self.odd.fussy and self.lag is None and np.hypot(*(self.bowl - self.plate)[:2]) < 0.03 and self.bowl[2] >= self.plate[2] and self.plate[2] > 0.5
        near = self.lag is not None
        on = (near, near or self.odd.touch and self.down is not None, False)
        self.judge.rows.append((bool(won), *map(bool, on)))
        st_ = self.state()
        self.keep(st_)
        for k, v in (("action_policy", np.full(7, np.nan) if action is None else np.array(action, float)), ("action_cmd", np.array(cmd, float)), ("held", held), ("sampled", bool(fresh)), ("own", -1 if held else int(won)), ("contact_mask", (np.array(on, np.uint32) << np.uint32(24)) | np.uint32(s % 7))):
            self.rows.setdefault(k, []).append(v)
        return st_

    def look(self, n):
        return self.eyes.look(n, self.flat()) if self.eyes else None

    # ---------------- 记 ----------------
    def fixture_placement(self):
        return FIXED

    def record(self, moved):
        n, a = len(self.slides), self.t["cell"] == sd.SLIDE
        told = {"goal_true_at_start": False, "slid": {"piece": (self.vec / 10).tolist() if a else None, "lift": self.lift, "pieces": n}, "placed": {}, "steps": self.n, "scene_name": "假的"}
        out = {k: np.array(v) for k, v in self.rows.items()} | {"fixture_names": np.array(list(FIXED)), "fixture_pos": np.array([p for p, _ in FIXED.values()]), "fixture_quat": np.array([q for _, q in FIXED.values()])}
        if not moved:
            return out, told
        return out | {"contact_class": np.array(["finger_l", "finger_r", "palm"]), "judge": np.array(self.judge.rows, bool), "slide_step": np.array([s for s, _, _ in self.slides], np.int16), "slide_before": np.array([a for _, a, _ in self.slides]).reshape(n, 79), "slide_after": np.array([b for *_, b in self.slides]).reshape(n, 79)}, told


class Glass:
    """假镜像：照整份状态画 V 的假画面。"""

    def __init__(self):
        self.world, self.pose = ps.World(), tuple(np.array(v) if np.ndim(v) else v for v in ps.POSE)
        self.scene = Sp(fixture_placement=lambda: FIXED)

    def open(self, main, seed):
        pass

    def shoot(self, flat):
        rgb, depth, who = self.world.picture(flat, flat[1:4])
        return rgb, depth, who == 0, np.array(flat[31:34])


EYES = {}


def eyes(how=se):
    """V 的假眼睛；它的耗时是照慢的编的，这里按六成算，平常的二十毫秒上下，赶得上写死的钟。"""
    if "e" not in EYES:
        EYES["e"] = Glass()
    link = ps.Fake("gdino", fool=False)
    link.eye.clock = lambda: 0.6 * link.time[0]
    return how.Eyes(EYES["e"], link)


def kit(t):
    return kit_of(odd(t).plan)


def one(t, how=se, meta=None):
    """假跑清单里的一项 → (存下的样子, 整张彩色)。how：接线的模块，弄错的时候换成改过的。"""
    env = Ground(t, eyes(how=how) if t["arm"] in sd.EYED else None)
    arrays, told, rgb = how.pack(how.play(kit(t), t, env, SPEC, CTL, TEXT), env, TEXT)
    return dict(arrays, meta=json.loads(json.dumps(told | stamp() | t | (meta or {}), ensure_ascii=False))), rgb


def stamp(commit="假的提交"):
    return {"git_commit": commit, "git_dirty": False, "ckpt_sha256": "假的模型", "ema": "假的"}


def ended(rec):
    """看真值的一份 → 假的旧记录：谓词连着 10 步成立就断，别的一样。"""
    won, run, T = rec["judge"][:, 0], 0, st.active(rec)
    for n in range(1, T + 1):
        run = run + 1 if won[n - 1] else 0
        if run == 10:
            T = n
            break
    keep = lambda k, v: v[:T + 1] if k == "flat" or k.startswith("state_") else v[:T]
    return {k: keep(k, rec[k]) for k in ("flat", "action_cmd", "action_policy", "walk_raw", "sampled", "walk_over", *(f"state_{f}" for f in st.KEYS))} | {"meta": {"samples": [s for s in rec["meta"]["samples"] if s["step"] <= T], "walk": rec["meta"]["walk"]}}


def item(t):
    return {"batch": t["batch"], "cell": t["cell"], "arm": t["arm"], "episode": t["episode"], "path": sd.path(t)}


# ======================================================================
# 手算例
# ======================================================================
class Claws:
    """手不动，爪子照写好的来：第几步发几。"""

    def __init__(self, claw):
        self.claw, self.calls = claw, 0

    def predict_action(self, obs, generator=None):
        import torch
        a = np.zeros((1, 8, 7), np.float32)
        a[0, :, 6] = [self.claw(8 * self.calls + i + 1) for i in range(8)]
        self.calls += 1
        return {"action": torch.from_numpy(a)}


def acted(T, claw, bowl, plate=lambda n: PLATE0, kind=lambda m: 0, a=lambda m: m + 1, pos=None, arm=sd.SEE):
    """照写好的一串走 play。claw(n) 第 n 步的爪子；bowl(n)、plate(n) 走完第 n 步的位置；kind(m)、a(m)、pos(m) 第 m 份报告。手在碗上面 5 毫米，两指隔 2 厘米。"""
    states = [{"obj_pos": np.array([bowl(n), [0, 0.2, 0.9], [-0.2, 0, 0.9], plate(n)], float), "obj_quat": np.tile([0.0, 0, 0, 1], (4, 1)), "site_pos": np.zeros((7, 3)), "fixture_qpos": np.zeros(4), "eef_pos": np.array(bowl(n)) + [0, 0, 0.005], "eef_quat": np.array([1.0, 0, 0, 0]), "gripper_qpos": np.array([0.01, -0.01])} for n in range(T + 25)]
    last, reports = 0, []
    for m in range(T + 25):
        last = m if kind(m) == 0 else last
        reports.append({"pos": np.array((pos or plate)(last), float), "of": last, "kind": kind(m), "a": 0 if m == 0 else a(m)})
    t = sd.task(sd.MAIN, sd.HERE, arm, 200)
    return se.play(kit_of(Claws(claw)), t, se.Tape(states, reports if arm == sd.SEE else []), SPEC, CTL, TEXT)


ON = PLATE0 + [0.01, 0, UP]                                         # 碗在盘子上
FAR = PLATE0 + [0.10, 0, 0.0]


def by_hand():
    """→ [(项, 对不对, 说明)]。每一个数都是先手算好写在这里的。"""
    out = []
    add = lambda name, ok, text="": out.append((name, bool(ok), str(text)))
    # 高度只看变化、手上的数
    f = se.Feed(True, 3)
    P = [((1.0, 2.0, 0.9101), 0, 0, 0), ((1.1, 2.1, 0.9151), 1, 0, 2), ((1.1, 2.1, 0.9151), 1, 5, 2), ((1.3, 2.3, 0.9001), 3, 0, 2), ((1.4, 2.4, 0.9101), 4, 0, 4)]
    for p, of, kind, a in P:
        f.add({"pos": np.array(p), "of": of, "kind": kind, "a": a})
    got = []
    for n in range(5):
        f.arrive(n)
        got.append((f.k, f.new, *f.fresh, *np.round(f.plate() - [0, 0, sd.Z], 9).tolist()))
    add("手上的：第 0 份的高度就当老地方的，以后只加变化；第 2 步一下到三份，用最新的；没有新的到就用旧的", got == [(0, 1, True, True, 1.0, 2.0, 0.0), (0, 0, False, True, 1.0, 2.0, 0.0), (3, 3, True, True, 1.3, 2.3, -0.01), (3, 0, False, True, 1.3, 2.3, -0.01), (4, 1, True, True, 1.4, 2.4, 0.0)], got)
    s = {"obj_pos": np.arange(12.0).reshape(4, 3), "obj_quat": np.zeros((4, 4)), "eef_pos": np.ones(3)}
    d = f.dress(s)
    add("换进去的只有盘子那一行的位置、朝向，真的那一份没有动；看真值的原样转交", np.array_equal(d["obj_pos"][:3], s["obj_pos"][:3]) and np.array_equal(d["obj_quat"][3], sd.Q) and s["obj_pos"][3].tolist() == [9, 10, 11] and se.Feed(False, 3).dress(s) is s)
    c = sl.Clock()
    a = [c.take(m in (0, 6, 7)) for m in range(12)]
    add("钟：连着两张都按名字找，第 6 张 6×50+140=440 → 第 9 步，第 7 张 580 → 12，以后 600、620、640、660 → 12、13、13、14", a == [0, 2, 3, 4, 5, 6, 9, 12, 12, 13, 13, 14], a)
    c = sl.Clock(100)
    add("钟：再晚两步，第 m 张 50m+120 毫秒 → 第 m + 3 步；正好 200 毫秒算第 4 步", [c.take(m == 0) for m in range(5)] == [0, 4, 5, 6, 7] and [sl.Clock.take(k, False) for k in [Sp(slow=0, m=2, t=180)]] == [4])
    # 相容
    grid = lambda n, m: np.array([[(i + 0.5) * sl.GRID, (j + 0.5) * sl.GRID, 0.9] for i in range(n) for j in range(m)])
    g = sl.Footprint(grid(10, 10))                                  # 占 0～9，往外长两格：−2～11
    pts = lambda good: np.r_[np.tile([[0.001, 0.001, 0.9]], (good, 1)), np.tile([[0.031, 0.001, 0.9]], (100 - good, 1))]
    lens = Sp(points=lambda m, depth: depth)
    eye = sl.Still(lens)
    eye.last, eye.print = (np.zeros((3, 3), bool), None), g
    add("相容：100 点里 95 点落在里面算相容，94 点算对不上；长出去两格算里面，三格不算", [eye.look(4, np.zeros((3, 3), bool), pts(k)) for k in (95, 94)] == [(5, 0.95), (4, 0.94)] and g.share(np.array([[11.5, 11.5], [-1.5, -1.5]]) * sl.GRID) == 1 and g.share(np.array([[12.5, 0.5], [0.5, -2.5]]) * sl.GRID) == 0)
    add("状态：前四样照眼睛的，不看脚印；新鲜的把脚印换掉", [eye.look(w, np.ones((3, 3), bool), pts(100))[0] for w in (1, 2, 3, 0)] == [1, 2, 3, 0] and eye.print is None)
    # 规则乙
    r = se.Rule(0, 3)
    at = lambda x, z=0.0: {"obj_pos": np.array([[x, 0, z], [0, 0, 0], [0, 0, 0], [0, 0, 0.0]])}
    add("区域：正好 3 厘米不算，差一点点算；正好一样高算，低一点点不算", [r.near(at(*v)) for v in ((0.03,), (float(np.nextafter(0.03, 0)),), (0.0, 0.0), (0.0, -1e-12))] == [False, True, True, False])
    r.begin(at(0.0))
    got = [r.push(at(0.0), -1.0, True, True) for _ in range(20)]
    add("规则乙：第 0 帧参与，第 4 步起成立，连着 12 步，第 15 步报", got.index(True) == 14 and [x[2] for x in r.rows[:6]] == [0, 0, 0, 0, 1, 2])
    r.begin(at(1.0))
    seq = [(at(0.0 if n in (1, 2, 5) else 1.0), -1.0) for n in range(1, 8)]
    add("规则乙：五步里三步在区域里才成立", [r.push(*v, True, True) or r.rows[-1][1] for v in seq] == [False, False, False, False, True, False, False])
    # 走 play：报、断了从头数、报告不行、第 300 步
    e = acted(60, lambda n: -1.0, lambda n: ON)
    add("一直在盘子上、一直张爪：第 15 步报，手上那份是第 14 张，新鲜；停住 20 步，爪子发 0", (e["event"], len(e["sent"]), {float(c[6]) for c in e["sent"][15:]}) == ({"kind": "放好了", "step": 15, "age": 1, "state": "新鲜"}, 35, {0.0}), e["event"])
    e = acted(60, lambda n: 1.0 if n == 10 else -1.0, lambda n: ON)
    add("第 10 步合了一下爪：从头数，第 22 步报", e["event"]["step"] == 22, e["event"])
    e = acted(60, lambda n: -1.0, lambda n: ON, kind=lambda m: 4 if 5 <= m <= 20 else 0)
    add("第 5～20 张对不上：第 15～21 步都不报，计数照数，第 22 步到了第 21 张新鲜的，当步报", (e["event"]["step"], e["rule"].rows[22][2]) == (22, 19), e["event"])
    e = acted(60, lambda n: -1.0, lambda n: ON, a=lambda m: m + 1 if m < 14 else max(m + 1, 18))
    add("第 15～17 步没有新的到：不报；第 18 步一下到四份，当步报", e["event"]["step"] == 18 and e["feed"].rows[18][:2] == (17, 4), (e["event"], e["feed"].rows[18][:2]))
    e = acted(60, lambda n: -1.0, lambda n: ON, kind=lambda m: 5 if m > 3 else 0)
    add("相容的也能报：盘子是 12 步以前看到的", e["event"] == {"kind": "放好了", "step": 15, "age": 12, "state": "相容"}, e["event"])
    for k, want in ((289, ("放好了", 300)), (290, ("没报", 300))):
        e = acted(300, lambda n: -1.0, lambda n, k=k: ON if n >= k - 2 else FAR)
        add(f"第 {k} 步起成立：{'正好第 300 步满 12，还报得出' if k == 289 else '第 300 步才 11，没报，也不停住'}", (e["event"]["kind"], e["event"]["step"], len(e["sent"])) == (*want, 320 if k == 289 else 300), e["event"])
    # 不在了：碗第 10 步拿起来
    up = lambda n: BOWL0 + [0, 0, 0.05 if n >= 10 else 0.0]
    shut = lambda n: 1.0
    gone = lambda s: (lambda m: 2 if m in s else 0)
    e = acted(60, shut, up, kind=gone(range(11, 60)))
    add("第 10 步拿起来，第 11 张起不在了：第 20 张是第 10 份，第 21 步到手，当步停", (e["changed"], e["event"]) == (10, {"kind": "盘子不见了", "step": 21}) and len(e["sent"]) == 41, e["event"])
    e = acted(60, shut, up, kind=gone([*range(11, 20), *range(21, 40)]))
    add("第 11～19 张只有 9 份，第 20 张又看见了：从第 21 张重新数，第 30 张满 10 份，第 31 步停", e["event"]["step"] == 31, e["event"])
    e = acted(60, shut, up, kind=gone(range(3, 60)))
    add("第 3 张起就不在了：拿起来以前拍的、第 10 张都不算，还是第 21 步停", e["event"]["step"] == 21, e["event"])
    e = acted(300, shut, up, kind=gone(range(11, 21)), a=lambda m: m + 1 if m < 20 else max(m + 1, 22))
    add("第 10 份“不在了”和后一份“看见了”同一步到手：先全处理完再看末尾，不算没了，走到第 300 步", e["event"] == {"kind": "没报", "step": 300}, e["event"])
    e = acted(300, lambda n: -1.0 if n == 15 else 1.0, up, kind=gone(range(11, 400)))
    add("拿起来以后张过一次爪：再怎么不在了也不按没了停", e["event"]["kind"] == "没报", e["event"])
    e = acted(60, shut, up, kind=lambda m: 1)
    add("第 0 张不新鲜：一步不动，报没看到盘子", (e["event"], e["sent"], e["mid"]) == ({"kind": "没看到盘子", "step": 0}, [], None), e["event"])
    e = acted(60, lambda n: -1.0, lambda n: ON, arm=sd.TRUTH)
    add("看真值的：每一步都算有新报告、都新鲜，第 15 步报，不带几步以前", e["event"] == {"kind": "放好了", "step": 15}, e["event"])
    # 说对的分类
    num = st.rules()

    def row(T, won, touch=(), kind="放好了"):
        n = T + (20 if kind != "没报" else 0)
        J = np.zeros((n, 4), bool)
        J[[k - 1 for k in won if k <= n], 0] = True
        J[-1, list(touch)] = True
        O = np.zeros((n + 1, 4, 3))
        rec = {"meta": {"event": {"kind": kind, "step": T}, "changed": 5}, "judge": J, "state_obj_pos": O, "state_obj_quat": np.tile([0.0, 0, 0, 1], (n + 1, 4, 1)), "rule_count": np.full(T + 1, 12)}
        b = st.brief(rec, {"batch": "main", "cell": "here", "arm": "truth", "episode": 200}, num)
        return b["placed"], b["right"], b["wrong"]
    every = range(1, 400)
    cases = [row(40, every), row(40, range(1, 40)), row(40, range(1, 60)), row(40, every, (2,)), row(40, range(41, 400)), row(300, (7,), kind="没报"), row(300, (), kind="没报"), row(40, (7,), kind="盘子不见了")]
    add("放成、说对、没说对算哪一类：八例", cases == [(True, True, None), (True, False, "报早了"), (True, False, "停住以后又不成立了"), (True, False, "手还碰着"), (False, False, "报早了"), (True, False, "没报"), (False, False, "没放成"), (True, False, "误停")], cases)
    # 判据的线
    F = lambda lo, hi=0: {"lo": Fraction(lo), "hi": Fraction(hi)}
    base = {"一": F(-4), "二": F(11), "三": F(-4), "四": F(0, 1)}
    V = lambda said=(500, 490), gone=(0, 38), **kw: st.verdict(base | kw, said, gone, num)
    tiny = Fraction(1, 10 ** 9)
    lines = [(V(), "一二三四五"), (V(一=F(-5)), "二三四五"), (V(一=F(-5 + tiny)), "一二三四五"), (V(二=F(10)), "一三四五"), (V(二=F(10 + tiny)), "一二三四五"), (V(三=F(-5)), "一二四五"), (V(四=F(0, 2)), "一二三五"), (V(四=F(0, 2 - tiny)), "一二三四五"), (V(said=(0, 0)), "一二四五"), (V(said=(500, 479)), "一二四五"), (V(said=(506, 480)), "一二四五"), (V(said=(505, 480)), "一二三四五"), (V(said=(600, 570)), "一二三四五"), (V(said=(600, 569)), "一二四五"), (V(gone=(1, 39)), "一二三四"), (V(gone=(0, 37)), "一二三四")]
    add("五条的线：端点碰线不过，差一点点就过；95% 含等号，480 含等号，一次都没报不过；半路没了 0 局、38 局", all("".join(k for k in "一二三四五" if v[k]) == w and v["都过"] == (w == "一二三四五") for v, w in lines), f"{len(lines)} 例")
    # 区间：每个起点 4 局，只有起点 0 的 4 局都多一个
    pick = st.picks()
    g = [(s, int(s == 0)) for s in range(50) for _ in range(4)]
    c = st.contrast([g], pick)
    hits = np.sort((pick == 0).sum(1))
    want = [Fraction(int(hits[i]), 1) + f * int(hits[i + 1] - hits[i]) for i, f in ((249, Fraction(39, 40)), (9749, Fraction(1, 40)))]
    add("区间：只有一个起点有差，端点就是它被抽到的次数的分位数 × 2 个百分点，线性插值；三格一样的数，等权以后不变", (c["diff"], c["lo"], c["hi"]) == (2, 2 * want[0], 2 * want[1]) and {k: st.contrast([g] * 3, pick)[k] for k in ("diff", "lo", "hi")} == {k: c[k] for k in ("diff", "lo", "hi")} and pick.shape == (10_000, 50), (str(c["lo"]), str(c["hi"])))
    add("McNemar：多 5 少 1 是 14/64；一样多是 1", st.mcnemar(5, 1) == Fraction(14, 64) and st.mcnemar(3, 3) == 1 and st.mcnemar(0, 0) == 1)
    # 晚于钟
    rec = {"eye_sec": np.array([0.9, 0.09, 0.02, 0.02]), "eye_still": np.array([0.0, 0.01, 0.0, 0.0]), "eye_a": np.array([0, 2, 3, 4])}
    add("晚于写死的钟：第 1 张 50 + 100 = 150 毫秒 > 100，晚；第 2 张 170 > 150，晚；第 3 张 190 不晚；第 0 张不算", st.behind(rec, num) == (2, 3))
    q = lambda deg: np.array([np.sin(np.radians(deg) / 2), 0, 0, np.cos(np.radians(deg) / 2)])
    O, Q = np.zeros((2, 4, 3)), np.tile([0.0, 0, 0, 1], (2, 4, 1))
    fell = lambda i, mm=0.0, deg=0.0, spin=0.0: st.knocked({"state_obj_pos": np.stack([O[0], O[0] + (np.arange(4) == i)[:, None] * [mm / 1000, 0, 0]]), "state_obj_quat": np.stack([Q[0], np.where((np.arange(4) == i)[:, None], q(deg) if not spin else [0, 0, np.sin(np.radians(spin) / 2), np.cos(np.radians(spin) / 2)], Q[0])])})
    add("碰倒：奶酪、酒瓶挪 20 毫米算，19.99 不算；歪 30.01 度算，29.9 不算，原地转 90 度不算；碗、盘子怎么动都不算", [fell(1, 20.0), fell(2, 19.99), fell(2, 0, 30.01), fell(1, 0, 29.9), fell(2, spin=90.0), fell(0, 500.0), fell(3, 500.0)] == [True, False, True, False, False, False, False])
    return out


# ======================================================================
# 故意弄错
# ======================================================================
def inspect_(rec, t, old=None, truth=None, replayed=True):
    """一份记录照正式的核法核 → 哪几条不过。"""
    x, num, other, bad = item(t), st.rules(), script(OTHER), set()
    bad |= {"9. 齐全（是不是这一局）"} if st.sourced(rec, x, {"commit": "假的提交", "ckpt_sha256": "假的模型", "ema": "假的"}) else set()
    if old is not None:
        bad |= {"2. 对旧记录"} if st.as_old(rec, old)[0] else set()
    if truth is not None:
        bad |= {"3. 喂真值"} if st.as_twin(rec, truth) else set()
    if "given" in rec:
        bad |= {"5. 收到的状态"} if st.received(rec, x, num, sd.Q)[0] else set()
        bad |= {"7. 接触"} if st.touched(rec)[0] else set()
    if "eye_n" in rec:
        bad |= {"5. 送给眼睛的"} if st.told_right(rec, x) else set()
    if t["batch"] == sd.GONE:
        bad |= {"半路没了的摆法"} if st.hidden(rec, x, num) else set()
    if replayed and t["arm"] == sd.SEE and "given" in rec:
        bad |= {"5. 重放"} if replays(rec, t)[0] else set()
    with tempfile.TemporaryDirectory() as tmp:                      # 复算那份读文件：存一份给它
        p = Path(tmp) / x["path"]
        p.parent.mkdir(parents=True)
        np.savez(p, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(rec["meta"])))
        got = other.job((tmp, (x["batch"], x["cell"], x["arm"], x["episode"])))
    return bad | ({f"6. 逐步复算（{got['bad'][0][:12]}）"} if got["bad"] else set())


def replays(rec, t, raw_rule=False):
    """第 5 条后一半：真盘子换成乱码，照存下的报告重放 → (哪几样不同, 区域或者计数有几步不同)。"""
    r = se.replay(kit(t), rec, t, SPEC, CTL, raw_rule=raw_rule)
    return replay_differs(rec, r)


def replay_differs(rec, r):
    if r is None:
        return ["走得比存下的还长"], 1
    I, _, count, _ = zip(*r["rule"].rows)
    n = min(len(I), len(rec["rule_in"]))
    bad = [w for w, ok in (("命令", np.array_equal(np.array(r["sent"]), rec["sent"])), ("报的事", r["event"] == rec["meta"]["event"]), ("收到的状态", np.array_equal(np.array(r["mid"].given), rec["given"])), ("区域", list(I) == rec["rule_in"].tolist()), ("计数", list(count) == rec["rule_count"].tolist())) if not ok]
    return bad, int((np.array(I[:n]) != rec["rule_in"][:n]).sum() + (np.array(count[:n]) != rec["rule_count"][:n]).sum())


TODO = []                                                           # 故意弄错的那几种：(弄错了什么, 怎么走, 该由哪一条抓住)；分进程的时候照编号取


def tried(i):
    what, f, want = TODO[i]
    try:
        got = f()
    except Exception as e:                                          # 跑到报错的不算抓住
        return what, f"报错了，不算：{type(e).__name__} {e}"[:160], False
    return what, "、".join(sorted(got)) or "没有响", any(g.startswith(want) for g in got) if want else not got


def poke(rec, f):
    rec = {k: json.loads(json.dumps(v)) if k == "meta" else np.array(v) for k, v in rec.items()}
    f(rec)
    return rec


def faults(n_jobs=14):
    """→ [(弄错了什么, 抓住它的几条, 抓住没有)]。先拿没弄错的走一遍，一条都不许响。"""
    TODO.clear()
    T = lambda c, w, e, b=sd.MAIN: sd.task(b, c, w, e)
    add = lambda what, f, want: TODO.append((what, f, want))
    A, S, G, L = T(sd.HERE, sd.SEE, 202), T(sd.SLIDE, sd.SEE, 203), T(sd.HERE, sd.SEE, 204, sd.GONE), T(sd.SLIDE, sd.LATE, 205)
    P5 = T(sd.HERE, sd.SEE, 203)                                    # 203 % 11 = 5：放下的时候盘子被推开 2 厘米，看得见的对不上旧脚印
    clean = lambda t: lambda: inspect_(one(t)[0], t, ended(one(t)[0]) if t["arm"] in (sd.TRUTH, sd.TWICE) else None)
    for t in (A, S, G, L, P5, T(sd.MOVED, sd.TRUTH, 201), T(sd.SLIDE, sd.TWICE, 207), T(sd.HERE, sd.SEE, 200, sd.NONE), T(sd.MOVED, sd.SEE, 220), T(sd.SLIDE, sd.SEE, 224)):
        add(f"什么都没弄错（{t['batch']} {t['cell']} {t['arm']} {t['episode']}）：一条都不许响", clean(t), None)

    def pair(f=lambda r: None, how=se):
        t = T(sd.MOVED, sd.FED, 201, sd.CHECK)
        return inspect_(poke(one(t, how)[0], f), t, truth=one(T(sd.MOVED, sd.TRUTH, 201))[0])
    add("什么都没弄错（喂真值的和真值那支）：一条都不许响", pair, None)
    bent = lambda t, *pairs, mod=se: lambda: inspect_(one(t, chain(mod, *pairs))[0], t)

    def chain(mod, *pairs):
        """改 see.py 的一处；改的是 still.py 就把改过的装进 see 里。"""
        if mod is se:
            return twisted(se, *pairs)
        m = twisted(se, "from cerebel.perception.still import FITS, KINDS, Clock, Still", "from cerebel.perception.still import FITS, KINDS")
        bad = twisted(sl, *pairs)
        m.Clock, m.Still = bad.Clock, bad.Still
        return m
    # 设计第 8 节第 9 条
    add("高度没对齐", bent(A, "sd.Z + (p[2] - first[2])", "p[2]"), "5. 收到")
    add("拿真值当眼睛的", bent(A, "out[\"obj_pos\"][self.row], out[\"obj_quat\"][self.row] = self.plate(), sd.Q", "pass"), "5. 收到")
    add("早到一步", bent(A, 'self.reports[self.k + 1]["a"] <= n', 'self.reports[self.k + 1]["a"] <= n + 1'), "6.")
    add("晚到一步", bent(A, 'self.reports[self.k + 1]["a"] <= n', 'self.reports[self.k + 1]["a"] < n'), "6.")
    # 按名字找的后面两步没有新的到；A（202）正好在那时候满 12 步
    add("没有新的到也报", bent(A, "return (True, True) if not self.by_eye else (self.new > 0,", "return (True, True) if not self.by_eye else (True,"), "6.")
    add("旧的当新鲜（新鲜的时候也不换脚印、不换来源）", bent(A, '"of": row["of"], "kind": kind', '"of": n, "kind": 0'), "6.")
    add("脚印用了上一帧的", bent(P5, "        if why == FRESH:\n            self.last", "        if why in (FRESH, HIDDEN):\n            self.last", mod=sl), "6.")
    add("对不上也报", bent(P5, 'in (FRESH, FITS))', 'in (FRESH, FITS, 4))'), "6.")
    add("谓词漏进规则乙", bent(A, "*feed.fresh), name_emb", "*feed.fresh) or env.judge.rows[-1][0], name_emb"), "6.")
    add("报完没停", lambda: inspect_(cut(one(A)[0]), A), "9.")
    add("停的时候张了爪", bent(A, "gripper=0.0)", "gripper=-1.0)"), "6.")
    add("拿起来以前就按没了停", bent(T(sd.HERE, sd.SEE, 200), "for m in range(self.k, -1 if changed is None else changed, -1):\n            if self.reports[m][\"kind\"] != AWAY:\n                break\n            n += 1\n        return n if changed is not None else 0", "for m in range(self.k, -1, -1):\n            if self.reports[m][\"kind\"] != AWAY and m > 5:\n                break\n            n += 1\n        return n + 10 * (self.k > 12)"), "6.")
    add("编号错位", lambda: inspect_(one(T(sd.HERE, sd.SEE, 201), meta={"file": A["file"]})[0], A), "9.")
    add("读错了对照", lambda: inspect_(one(T(sd.MOVED, sd.TRUTH, 201))[0], T(sd.MOVED, sd.TRUTH, 201), ended(one(T(sd.HERE, sd.TRUTH, 201))[0])), "2.")
    # 另加的
    add("规则乙读了换以前的状态", bent(T(sd.HERE, sd.SEE, 211), 'rule.push(raw["state"] if raw_rule else inner.state', 'rule.push(raw["state"]'), "5. 重放")
    add("老地方的朝向没换进去", bent(A, "out[\"obj_quat\"][self.row] = self.plate(), sd.Q", "out[\"obj_quat\"][self.row] = self.plate(), out[\"obj_quat\"][self.row]"), "5. 收到")
    add("再晚两步那支没有晚", bent(L, 'Clock(t["slow"])', "Clock(0)"), "6.")
    add("按名字找的也按 20 毫秒算", bent(S, "(SEARCH if looked else PLAIN)", "PLAIN", mod=sl), "6.")
    add("脚印少膨胀一次", bent(P5, "for _ in range(GROW):", "for _ in range(GROW - 1):", mod=sl), "6.")
    add("喂真值的其实喂了看到的", lambda: pair(how=twisted(se, 't["arm"] in sd.BY_EYE\n', 't["arm"] in sd.EYED\n')), "3.")
    add("补偿只算两次那支用了 P 的类", bent(T(sd.SLIDE, sd.TWICE, 207), "(SeeWalk if t[\"arm\"] == sd.TWICE else SeeFollow)", "(SeeFollow)"), "6.")
    for what, t, f, want in (("实发的命令差 1e-6", A, lambda r: r["action_cmd"].__setitem__((20, 0), r["action_cmd"][20, 0] + 1e-6), "6."), ("报早记了一步", A, lambda r: r["meta"]["event"].update(step=r["meta"]["event"]["step"] - 1), "6."), ("到手步改了一张", A, lambda r: r["eye_a"].__setitem__(9, 11), "6."), ("状态改了一张", A, lambda r: r["eye_kind"].__setitem__(9, 5), "6."), ("圈少了一个像素", A, lambda r: r["eye_ring"].__setitem__((3, int(np.flatnonzero(r["eye_ring"][3])[90])), 0), "6."), ("计数改了一步", A, lambda r: r["rule_count"].__setitem__(-1, 99), "6."),
                             ("裁判的手掌改了一步", A, lambda r: r["judge"].__setitem__((40, 3), True), "7."), ("真跑的盘子差一个末位", T(sd.MOVED, sd.TRUTH, 201), lambda r: r["flat"].__setitem__((9, 31), np.nextafter(r["flat"][9, 31], 9)), "2."), ("眼睛的进程里有 MuJoCo", A, lambda r: r["meta"]["last"].update(barred=["mujoco"]), "5. 送"), ("另送了真盘子给眼睛", A, lambda r: r["meta"]["sent"].update({"see depth plate rgb": 1}), "5. 送"), ("提交不对", A, lambda r: r["meta"].update(git_commit="别的"), "9."),
                             ("藏的时候碗也动了", G, lambda r: r["slide_after"].__setitem__((0, 10), 9.0), "半路"), ("藏晚了一步", G, lambda r: r["slide_step"].__setitem__(0, r["slide_step"][0] + 1), "半路"), ("藏了以后画面里还有", G, lambda r: r["eye_truth"].__setitem__((-1, 0), 1), "半路"), ("镜像的设施摆错了", A, lambda r: r["mirror_pos"].__setitem__((0, 0), 9.0), "9."), ("滑的向量不是那一局的", S, lambda r: r["meta"]["slid"]["piece"].__setitem__(0, 0.0), "9.")):
        add(f"改记录：{what}", lambda t=t, f=f: inspect_(poke(one(t)[0], f), t, ended(one(t)[0]) if t["arm"] == sd.TRUTH else None, replayed=False), want)
    add("重放抓得住：故意让规则乙读原状态里的盘子（乱码）", lambda: {"5. 重放"} if replays(one(A)[0], A, raw_rule=True)[1] else set(), "5. 重放")
    with get_context("fork").Pool(n_jobs) as pool:
        return pool.map(tried, range(len(TODO)), chunksize=1)


def cut(rec):
    """报完没停：停住的 20 步没有。"""
    T = st.active(rec)
    return {k: v if k == "meta" or np.ndim(v) == 0 else v[:T + 1] if k == "flat" or k.startswith("state_") else v[:T] if len(v) == T + 20 else v for k, v in rec.items()}


# ======================================================================
# 假批次：照登记的清单从头走
# ======================================================================
def fake_one(base, commit, old_root, t):
    rec, rgb = one(t, meta=stamp(commit))
    p = Path(base) / sd.path(t)
    save(p, rec)
    if rgb is not None:
        (p.parent.parent / "full").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p.parent.parent / "full" / p.name, rgb=rgb)
    if t["batch"] == sd.MAIN and t["arm"] == sd.TRUTH or t["batch"] == sd.CHECK and t["arm"] == sd.TWICE:
        save(Path(old_root) / Path(st.old_of(t["cell"], t["arm"], t["episode"])).name, ended(rec))
    return len(rec["flat"])


def save(p, rec):
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(rec["meta"], ensure_ascii=False)))


def whole_batch(run, n_jobs=14):
    """run：入口脚本那个模块。→ [(项, 过没有, 说明)]。"""
    names = ("BASE", "sealed", "golden_same", "weights", "before_run", "redrawn", "replayed", "old_path", "set_down")
    keep, out, clean, commit = {k: getattr(run, k) for k in names}, [], run.batch.need_clean, "假" * 40
    with tempfile.TemporaryDirectory() as tmp:
        base, old = Path(tmp) / "see", Path(tmp) / "old"
        try:
            run.BASE, run.sealed, run.golden_same, run.weights, run.before_run, run.set_down, run.batch.need_clean = base, lambda: ([], 11107), lambda: (True, "假的"), lambda: [], lambda c: [], lambda: ("假的", True, "假的"), lambda: None
            run.redrawn, run.old_path = lambda: ("4. 假的重画", True, "假的"), lambda p: str(old / Path(p).name)
            run.replayed = lambda: run.replay_item([(sd.path(t), *both_ways(base, t)) for t in run.thirty()])
            t0, jobs = time.time(), [t for b in sd.BATCHES for t in sd.tasks(b)]
            for b in sd.BATCHES:
                (base / b).mkdir(parents=True)
                (base / b / "plan.json").write_text(json.dumps({"batch": b, "commit": commit, "ckpt_sha256": "假的模型", "ema": "假的", "tasks": sd.tasks(b)}))
                (base / b / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 1, "group": "eye", "card before": [], "card most": 0}) + "\n")
            with Pool(n_jobs) as pool:
                steps = pool.map(partial(fake_one, base, commit, old), jobs, chunksize=2)
            (base / "synth").mkdir()
            (base / "synth/report.json").write_text(json.dumps({"passed": True, "commit": commit, "items": [], "mutants": 0}))
            said = io.StringIO()

            def quiet(f):
                said.seek(0)
                said.truncate()
                with contextlib.redirect_stdout(said):
                    return f()
            lines = lambda: [x for x in said.getvalue().splitlines() if "**不通过**" in x or x.startswith("- ")]
            for name, f in (("核对用的 50 局先核", run.gate_check), ("先跑的 30 局先核", run.gate_first)):
                ok = quiet(lambda f=f: f(n_jobs))
                out.append((f"假批次：{name}，过了", ok, "；".join(lines()[:3]) or "全过"))
            ok = quiet(lambda: run.verify(n_jobs))
            R = json.loads((base / "report/report.json").read_text())["R"] if ok else {}
            out.append((f"假批次：照登记的清单 {len(jobs):,} 局、{sum(steps):,} 帧从头走完，核对全过，出了报表", ok, f"{time.time() - t0:.0f} 秒；{R.get('判')}" if ok else "；".join(lines()[:5])))
            if ok:
                A = R["各支"]
                kinds = {k for v in A.values() for k, n in v["没说对"].items() if n}
                out.append(("假批次里各种情形都有：没说对的几类，相容、对不上，重找，碰倒", kinds >= {"没放成", "没报", "报早了", "停住以后又不成立了", "手还碰着"} and all(sum(v["状态"][k] for v in A.values() if "状态" in v) for k in ("相容", "对不上")) and sum(v["按名字重找"][0] for v in A.values() if "状态" in v) > 0 and sum(v["碰倒别的"] for v in A.values()) > 0, "、".join(sorted(kinds))))
                shutil.move(base / "report", base / "kept")

            def broken(what, do, undo, want):
                do()
                try:
                    passed = quiet(lambda: run.verify(n_jobs))
                    hit = [x for x in said.getvalue().splitlines() if "**不通过**" in x]
                    out.append((f"弄坏假批次：{what} → 停，不写报表", not passed and any(want in h for h in hit) and not (base / "report").exists(), "；".join(h.split("|")[1].strip()[:34] for h in hit)))
                finally:
                    undo()
            a, b, away = base / "main/steps/moved_see_ep233.npz", base / "main/steps/slide_twice_ep240.npz", base / "away.npz"
            c, d = base / "main/steps/slide_twice_ep241.npz", base / "main/steps/here_see_ep250.npz"
            if ok:
                broken("少一局", lambda: a.rename(away), lambda: away.rename(a), "齐全")
                broken("两局换了名字", lambda: (b.rename(away), c.rename(b), away.rename(c)), lambda: (b.rename(away), c.rename(b), away.rename(c)), "齐全")

                def tamper():
                    shutil.copy(d, away)
                    save(d, poke(st.load(d), lambda r: r["judge"].__setitem__((slice(None), 0), True)))
                broken("裁判的谓词改成一直成立，报表和复算都会跟着变，接触、逐步都对", tamper, lambda: shutil.move(away, d), "谓词")
                was = st.brief
                broken("报表那边把停住以后不成立的也算说对", lambda: setattr(st, "brief", twisted(st, "bool(won[T - 1] and won[-1] and", "bool(won[T - 1] and").brief), lambda: setattr(st, "brief", was), "另写的脚本重算报表")
        finally:
            run.batch.need_clean = clean
            for k, v in keep.items():
                setattr(run, k, v)
    return out


def both_ways(base, t):
    rec = st.load(Path(base) / sd.path(t))
    return replays(rec, t)[0], replays(rec, t, raw_rule=True)[1]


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
