"""对准（J）的合成检查和假记录（设计见 docs/gen2/align.md 第 6 节第 5、9 条和登记），不开仿真。

    python -m cerebel.evaluation.align_synth
真的 Align、Pausable、Cerebel、运行循环、摆场景的外壳和记录的写法；世界和策略是假的。
World   手一步只走命令的一部分，还带一点惯性；爪子合在东西上才拿得起来，会滑脱；东西之间会碰着；#9 有的起点碗靠在盘子边上，盘子一挪开就落下去
Route   照老路走的假策略：只看喂进去的手和爪子，几乎不看东西在哪；动作里有随机流取的小数，喂错一点动作就变
Script  高度、开度、爪子都照剧本：专门走刚好 8 厘米、满 8 步、等边界时掉了这些边上的情形
starts  j 的补充（2026-12-28）：#9 起点 6、21 的 8 个编号五支齐全，另加三个别的起点，仿真状态 79 个数照真的列序；故意弄错一样一样试，记下是哪一条抓住的
写法同 feel_synth：每条检查 → 问题列表（CHECKS），真代码上一个问题都没有；再把每条规矩故意弄错一次（FAULTS），同一批检查应当查得出，跑到报错的不算。
"""
import json
import os
import re
from collections import Counter
from functools import cache
from multiprocessing import Pool
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.config import Config
from cerebel.control import LIBERO_OSC_ACTIONS
from cerebel.envs.libero.specs import OBJECTS, SITES
from cerebel.evaluation import align as al
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import align_replay as ar
from cerebel.evaluation import align_stats as st
from cerebel.evaluation import pause_design as pd
from cerebel.evaluation import pause_synth as ps
from cerebel.evaluation import stopgo_synth as syn
from cerebel.evaluation.align_design import ALIGN, GOAL, HERE, NOW, STOP, THING, arm
from cerebel.evaluation.edge_synth import fresh as fresh_of
from cerebel.evaluation.handoff import Kit

VEC = {t: np.full(512, float(i), np.float32) for i, t in enumerate(ps.TEXTS)}
TABLE, HOVER, WIDE = 0.9, 0.12, 0.08                                # 桌面；悬着多高；爪子张到头的开度
SPOTS = {pd.BOWL: (-0.09, 0.0), pd.CHEESE: (-0.05, 0.13), pd.BOTTLE: (-0.2, -0.05), pd.PLATE: (0.05, -0.02)}
SIZE = {pd.BOWL: 0.05, pd.CHEESE: 0.02, pd.BOTTLE: 0.03, pd.PLATE: 0.07}
LEANING, NOWHERE = (6, 21), (17, 117)                               # #9 碗靠着盘子的起点；怎么挪都不成的编号
TEST_STARTS = {1: ((-88.70, -1.36), (-260.61, 211.01)), 2: ((-199.99, -50.42), (28.08, -255.75)), 7: ((-49.37, 130.42), (-89.28, -0.75)), 9: ((-89.23, -1.07), (49.67, -20.52))}      # 测试那 50 个起点的平均（毫米）：不许拿来当老地方
main_ = lambda o: f"{o}_main"


def say(bad, tag=""):
    return lambda cond, what: None if cond else bad.append(f"{tag}{what}")


# ======================================================================
# 假世界
# ======================================================================
class Hands:
    """Placed 要的那几样仿真接口。"""

    def __init__(self, w):
        self.w = w

    def translate_object(self, name, dpos):
        self.w.shove(name, np.asarray(dpos, float))

    def contacts_of(self, name):
        return self.w.beside(name)


class World:
    """seed、init（第几个起点）定下一局：东西和标记点摆得有一点不一样，还有几样毛病：滑脱、手扫到目的地、手臂蹭到目的地。rate：手一步走命令的几成。"""
    control_spec, state_spec, settle_steps = LIBERO_OSC_ACTIONS, ps.SPEC, 10

    def __init__(self, k, rate=1.0, plain=False):
        self.k, self.job, self.rate, self.plain, self.contacts = k, ad.JOBS[k], rate, plain, []

    physics = property(Hands)
    obj = property(lambda self: np.array([self.pos[o] for o in OBJECTS]))      # SynLog 要的

    def reset(self, init=None, seed=None, fixtures=None):
        r, b, self.seed = np.random.default_rng([31, self.k, init or 0]), np.random.default_rng([32, seed or 0]), seed or 0
        near = 0.0 if self.plain else 0.006
        self.pos = {o: np.array([*(np.array(SPOTS[o]) + near * r.normal(size=2)), TABLE]) for o in OBJECTS}
        self.sites = np.array([[0.02 * i, 0.3, TABLE + 0.1] for i in range(len(SITES))])
        for i, x in enumerate(self.job.sites):
            self.sites[SITES.index(x)] = [*(np.array(self.job.old[1]) + near * b.normal(size=2) + 0.01 * i), TABLE]
        self.quat, self.vel, self.hum = {o: np.array([0, 0, 0, 1.0]) for o in OBJECTS}, {o: 1e-4 * r.normal(size=6) for o in OBJECTS}, np.zeros(9)      # 速度只进仿真状态；hum：手臂手指速度末位的差
        self.init = init or 0
        self.lean = self.k == 9 and (init or 0) in LEANING
        if self.lean:                                               # 碗靠在盘子边上，歪着
            self.pos[pd.BOWL][:2] = self.pos[pd.PLATE][:2] + [-0.1195, 0.0]
            self.pos[pd.BOWL][2], self.quat[pd.BOWL] = TABLE + 0.0007, Rotation.from_rotvec([0, np.radians(2.0), 0]).as_quat()
        self.p, self.v, self.R = np.array([-0.15, 0.05, TABLE + 0.2]), np.zeros(3), Rotation.from_rotvec([0.1, 0, 0])
        self.grip, self.t, self.x, self.lag, self.wall = np.array([1.0, -1.0]), 0, 0, None, set()
        odd = lambda p: not self.plain and b.random() < p
        self.slips, self.sweep, self.graze = (int(b.integers(3, 25)) if odd(0.08) else None), odd(0.3) and self.k == 7, odd(0.25)
        self.up_for = 0
        return self._state()

    def _state(self):
        return {"obj_pos": np.array([self.pos[o] for o in OBJECTS]), "obj_quat": np.array([self.quat[o] for o in OBJECTS]), "site_pos": self.sites.copy(), "fixture_qpos": np.zeros(4), "eef_pos": self.p.copy(), "eef_quat": self.R.as_quat(), "gripper_qpos": np.array([0.5, -0.5]) * self.opening()}

    def flat(self):
        """仿真状态 79 个数，照真的列序（align_stats.COLS）。"""
        q = lambda o: self.quat[o][[3, 0, 1, 2]]
        return np.concatenate([[self.t / 20], self.p, self.R.as_rotvec(), [0.1], np.array([0.5, -0.5]) * self.opening(), *(np.r_[self.pos[o], q(o)] for o in OBJECTS), np.zeros(4), np.r_[self.v, np.zeros(6)] + self.hum, *(self.vel[o] for o in OBJECTS), np.zeros(4)])

    def opening(self):
        w = WIDE * (1 + self.grip[0]) / 2
        return max(w, 0.02) if self.lag is not None else w

    # ---------------- 摆场景 ----------------
    def shove(self, name, d):
        self.pos[name] = self.pos[name] + d
        if d.any() and self.seed % ad.STEP in NOWHERE:
            self.wall.add(name)
        if name == pd.PLATE and d.any() and self.lean:
            self.lean = False                                       # 盘子挪开，碗落下去
            self.vel[pd.BOWL] = self.vel[pd.BOWL] + 1e-3
            if self.init == LEANING[1]:                             # 真的起点 21：奶酪、酒瓶的朝向，手臂手指、奶酪、酒瓶的速度，差在末位
                self.quat[pd.CHEESE], self.quat[pd.BOTTLE] = np.array([3.55e-17, 0, 0, 1.0]), np.array([0, 6.4e-19, 0, 1.0])
                self.hum, self.vel[pd.CHEESE], self.vel[pd.BOTTLE] = np.full(9, 1.7e-18), self.vel[pd.CHEESE] + 5.4e-15, self.vel[pd.BOTTLE] + 5e-16

    def beside(self, name):
        near = {main_(o) for o in OBJECTS if o != name and np.linalg.norm((self.pos[o] - self.pos[name])[:2]) < SIZE[o] + SIZE[name] - 1e-9}
        return {"table"} | near | ({"wall"} if name in self.wall else set())

    def hold(self, n):
        if self.k == 9 and not self.lean:                           # 没靠着的都放平
            self.pos[pd.BOWL][2], self.quat[pd.BOWL] = TABLE, np.array([0, 0, 0, 1.0])
        return self._state()

    # ---------------- 走一步 ----------------
    def where(self):
        """目的地的水平位置。"""
        return self.sites[SITES.index(self.job.goal), :2] if self.job.sites else self.pos[self.job.goal][:2]

    def step(self, cmd):
        o, c = self.job.thing, np.clip(cmd, -1, 1)
        self.t, self.x = self.t + 1, self.x + int(cmd[6] != 0)
        self.v = 0.25 * self.rate * 0.05 * c[:3] + 0.2 * self.v
        self.p = self.p + self.v + (np.array([1e-4, 0, -1e-4]) if cmd[6] == 0 and not self.plain else 0)      # 停着也慢慢漂
        self.R = Rotation.from_rotvec(c[3:6] * 0.12) * self.R
        self.grip = np.clip(self.grip + np.array([-0.25, 0.25]) * np.sign(cmd[6]), -1, 1)
        if self.lag is None and cmd[6] > 0 and self.opening() <= 0.03 and np.linalg.norm((self.pos[o] - self.p)[:2]) < 0.022 and self.p[2] < TABLE + 0.03:
            self.lag, self.up_for = self.pos[o] - self.p, 0
            self.lean = False
        if self.lag is not None:
            self.pos[o] = self.p + self.lag
            self.up_for += self.pos[o][2] > TABLE + 0.035
            if cmd[6] < 0 and self.opening() > 0.02 or self.slips is not None and self.up_for >= self.slips:
                self.slips = None if cmd[6] >= 0 else self.slips
                self.lag, self.pos[o] = None, np.array([*self.pos[o][:2], TABLE])
        self.contacts = self.touch()
        return self._state()

    def touch(self):
        o, g, out = self.job.thing, self.job.goal, []
        low, over = self.p[2] < TABLE + 0.05, np.linalg.norm(self.p[:2] - self.where()) < 0.06
        if self.lag is not None:
            out += [(ps.L, main_(o)), (ps.R, main_(o))]
        if self.job.sites:
            return out + ([(ps.PALM, "flat_stove_1_button")] if low and over else [])
        if self.sweep and self.lag is None and low and self.x < 40:   # 下去抓的时候扫到目的地，还推开一点
            out.append((ps.PALM, main_(g)))
            self.pos[g] = self.pos[g] + [0.0008, 0, 0]
        if self.graze and self.lag is not None and self.p[2] > TABLE + 0.09 and over:
            out.append(("robot0_link7", main_(g)))
        if low and over and self.lag is not None:
            out.append((ps.PALM, main_(g)))
        if np.linalg.norm((self.pos[o] - self.pos[g])[:2]) < SIZE[o] + SIZE[g] - 1e-9 and self.pos[o][2] < TABLE + 0.045:
            out.append((main_(o), main_(g)))
        return out

    def check(self, goal):
        if ps.GOALS.index(goal) != self.k or self.t == 0:
            return False
        o = self.pos[self.job.thing]
        return bool(self.lag is None and o[2] < TABLE + 0.01 and np.linalg.norm(o[:2] - self.where()) < 0.03)

    try_check = check


class Route:
    """照老路走：第一样 → 抬 → 目的地 → 放。只看喂进去的手和两帧的开度，东西在哪只看 eye 那么一点。一次给 n 步，自己往前推。noise：动作里随机流的分量。"""

    def __init__(self, k, n, noise=0.08, eye=0.06):
        self.job, self.n, self.noise, self.eye = ad.JOBS[k], n, noise, eye

    def targets(self, obs):
        o, s, j = obs["objects"][0, -1, :, :2].double().numpy(), obs["sites"][0, -1, :, :2].double().numpy(), self.job
        seen = o[OBJECTS.index(j.thing)], s[SITES.index(j.goal)] if j.sites else o[OBJECTS.index(j.goal)]
        return [np.array(a) + self.eye * (b - a) for a, b in zip(j.old, seen)]

    def predict_action(self, obs, generator=None):
        import torch
        h, (get, put) = obs["proprio"][0].double().numpy(), self.targets(obs)
        p, w, trend = h[1, :3].copy(), h[1, 9] - h[1, 10], (h[1, 9] - h[1, 10]) - (h[0, 9] - h[0, 10])
        mode = "合" if trend < -1e-6 or 0.012 < w < 0.05 and trend < 1e-6 else "张"
        out, extra = [], self.noise * torch.randn((self.n, 7), generator=generator).double().numpy()
        for i in range(self.n):
            go, to = np.zeros(3), get if mode == "张" else put
            d, far = to - p[:2], np.linalg.norm(to - p[:2]) > 0.008
            if mode == "张" and w > 0.055:                          # 没张开以前不走，不然把东西带走
                go = np.r_[d, TABLE + HOVER - p[2]] if far else np.r_[d, TABLE + 0.012 - p[2]]
                if not far and p[2] < TABLE + 0.016:
                    mode, go = "合", go * 0
            elif mode == "合" and w <= 0.03:
                if w < 0.012:                                       # 合空了：张开重来
                    mode, go = "张", np.array([0, 0, 0.02])
                elif far:
                    go = np.array([0, 0, 0.02]) if p[2] < TABLE + 0.09 else np.r_[d, TABLE + HOVER - p[2]]
                elif p[2] > TABLE + 0.034:
                    go = np.r_[d, TABLE + 0.03 - p[2]]
                else:
                    mode = "张"
            g = 1.0 if mode == "合" else -1.0
            a = np.clip(np.r_[go / 0.0125, np.zeros(3)] + extra[i, :6] * [1, 1, 1, 0.3, 0.3, 0.3], -0.95, 0.95)
            p, w = p + 0.0125 * a[:3], float(np.clip(w - 0.01 * g, 0.02 if mode == "合" else 0, WIDE))
            out.append(np.r_[a, g])
        return {"action": torch.tensor(np.array(out), dtype=torch.float32)[None]}


class Log(ps.SynLog):
    """SynLog 只认碗和两根手指；这里照真的来：contact_mask 以碗为一边，另一边什么都算；cap_ 那几列只有机器人碰着的。"""

    def _state(self, state):
        self._add(flat=self.scene.flat(), **{f"state_{k}": np.array(v) for k, v in state.items()})

    def arrays(self, meta):
        T, hits = len(self.rows["pred"]), sorted(set(self.hits))
        out, B, bowl = super().arrays(meta), ps.BODIES, ps.BODIES.index(main_(pd.BOWL))
        other = sorted({a + b - bowl for _, a, b in hits if bowl in (a, b)})
        mask = np.zeros((T, len(other)), np.uint32)
        for t, a, b in hits:
            if bowl in (a, b):
                mask[t, other.index(a + b - bowl)] |= np.uint32(1 << (t % 25))      # 25 个子步里随便哪一个
        robot = np.array([h for h in hits if B[h[1]].startswith(st.ROBOT) or B[h[2]].startswith(st.ROBOT)], np.int64).reshape(-1, 3)
        return dict(out, contact_bodies=np.array([B[i] for i in other], dtype=str), contact_class=np.array(["?"] * len(other), dtype=str), contact_mask=mask, cap_contact_step=robot[:, 0], cap_contact_body=robot[:, 1:].astype(np.int16), cap_contact_force=np.ones(len(robot)), cap_contact_subs=np.ones(len(robot), np.int16))


def kit_of(policy):
    import torch
    return Kit(policy, Config(), lambda s: torch.from_numpy(VEC[s].copy()), None, dict(zip(ps.TEXTS, ps.GOALS)), {}, LIBERO_OSC_ACTIONS)


def play(task, world=None, policy=None, cls=None, raw=False):
    """→ 一个假记录，走真的 run_basic。raw：不包外面那层摆场景的（旧的手续）。挪不成的抛 NoPlace。"""
    k = task["instr"]
    world, policy = world or World(k), policy or Route(k, Config().n_action_steps)
    scene = world if raw else al.place(world, task, ps.GOALS[k])
    log = Log(scene)
    r, full = al.run(scene, kit_of(policy), task, ps.TEXTS[k], ps.GOALS, task["start"], log=log, cls=cls or al.Align)
    more = {} if raw else {"placed": scene.told}
    rec = {**log.arrays({**task, **{a: b for a, b in r.items() if a not in task}, **more}), **full}
    return dict(rec, meta=json.loads(str(rec["meta"])))


def play_old(task):
    """旧的那一批怎么跑的：没有对准这一层。"""
    from cerebel.evaluation import feel as fl
    world, k = World(task["instr"]), task["instr"]
    log = Log(world)
    r, _ = fl.run(world, kit_of(Route(k, Config().n_action_steps)), task, ps.TEXTS[k], ps.GOALS, task["start"], log=log)
    rec = log.arrays({**task, **{a: b for a, b in r.items() if a not in task}})
    return dict(rec, meta=json.loads(str(rec["meta"])))


@cache
def fresh():
    class Fresh(dict):
        def __missing__(self, seed):
            self[seed] = fresh_of(seed)
            return self[seed]
    return Fresh()


@cache
def table():
    return 2 * np.pi * np.random.default_rng(ad.ANGLE_SEED).random((11, 400, 2, 10))


def feeds(rec):
    return ar.feeds_check(rec, VEC[ps.TEXTS[rec["meta"]["instr"]]], None, Config())


def team(k, e, **kw):
    """同一个编号的几支 → ({支: 记录}, {支: 挪不成的说明})。"""
    R, lost = {}, {}
    for w in ad.arms(k, e):
        try:
            R[w] = play(ad.task(*w.split("_"), k, e), **{a: f() for a, f in kw.items()})
        except al.NoPlace as x:
            lost[w] = json.loads(json.dumps(x.told))
    return R, lost


# ======================================================================
# 检查
# ======================================================================
def straight():
    """都没挪、挪要抓的、挪目的地，三种做法都走：照正式的核法核；没有噪声、几乎不看东西的假策略，挪了照现在做不成，对准做得成，喂进去的手和没挪时一样；手慢，40 步挪不到位的也走。"""
    bad = []
    for k in ad.INSTR:
        dull = lambda k=k: Route(k, 8, noise=0.0, eye=0.0)
        R, lost = team(k, 3, world=lambda k=k: World(k, plain=True), policy=dull)
        ok = say(bad, f"#{k}：")
        got = st.group_check(R, lost, table(), fresh(), k, 3)
        x = [y for y in got["bad"] if "随机流" not in y or "不是这个" in y]
        ok(not x and not got["old"] and not got["notes"], f"{x[:2]}")
        ok(not [y for r in R.values() for y in feeds(r)], f"喂的和另拼的不同 {[y for r in R.values() for y in feeds(r)][:2]}")
        won = {w: r["meta"]["success"] for w, r in R.items()}
        ok(all(v == (w.startswith(HERE) or w.endswith(ALIGN)) for w, v in won.items()), f"做没做成 {won}")
        base = R[arm(HERE, ALIGN)]["fed_hand"]
        for a in (THING, GOAL):
            if arm(a, ALIGN) in R:
                y = R[arm(a, ALIGN)]
                ok(len(y["fed_hand"]) == len(base) and np.abs(y["fed_hand"][..., :3] - base[..., :3]).max() < 0.004, "对准以后，喂进去的手和没挪时差得多")
                ok(all(m["near"] and abs(np.linalg.norm(m["want"]) - np.linalg.norm(m["got"])) < 0.002 for m in y["meta"]["moves"]) and len(y["meta"]["moves"]) == 2, f"挪手 {y['meta']['moves']}")
    for a, w in ((THING, ALIGN), (GOAL, ALIGN), (HERE, STOP)):      # 手慢四倍
        r = play(ad.task(a, w, 7, 3), World(7, rate=0.15), Route(7, 8))
        x = st.one_check(r, fresh()) + feeds(r)
        m = r["meta"]["moves"][0]
        say(bad, f"手慢，{a} {w}：")(not x and (a != THING or m["held"] == ad.MOST and not m["near"]), f"{x[:2]} {m}")
    return bad


def messy(n=26):
    """带噪声、滑脱、扫到目的地、手臂蹭着的假世界：同编号的几支照正式的核法核一遍，喂的和另拼的逐位相同；该走到的都走到过。"""
    bad, went = [], set()
    for k in ad.INSTR:
        for e in range(n):
            R, lost = team(k, e)
            x, ok = st.group_check(R, lost, table(), fresh(), k, e), say(bad, f"#{k} {e} 号：")
            ok(not x["bad"], f"{x['bad'][:2]}")
            ok({y[1] for y in x["old"]} == ({e} if k == 9 and e in st.SLIP else set()), f"原来的 j 没过的 {x['old']}")
            f = [y for r in R.values() for y in feeds(r)]
            ok(not f, f"喂的和另拼的不同 {f[:2]}")
            went |= {"放过 j"} if x["notes"] else set()
            went |= {"挪不成"} if lost else set()
            for w, r in R.items():
                y = st.facts(r)
                went |= {w, y["kind"] or "做成", *(["停着碰着"] if y["still hit"] else [])} | ({"只挪了一次"} if len(y["moves"]) == 1 else set()) | {"换过方向" for t in [r["meta"]["placed"]["tries"]] if len(t) > 1}
            went |= {v if isinstance(v, str) else "有 G" for r in [st.row_of(R, lost, k, e)] if not x["bad"] for p in r["pairs"].values() for a, v in p.items() if a == "common"}
    lack = {"放过 j", "挪不成", "做成", *st.KINDS[:3], "只挪了一次", "换过方向", "有 G", st.EARLY, st.NO_LIFT} - went
    say(bad)(not lack, f"没走到 {lack}")
    return bad


class Zero(al.Align):
    """对准的开关开着，要挪的、记的账、目的地的偏差都强制成 0。"""

    def measure(self, which, state):
        return np.zeros(2)

    def account(self, want, got):
        return np.zeros(2)


def zeros():
    """对准，把要挪的和记的账都强制成 0：喂的、发的和"只停"逐位相同。"现在"和没有这一层时逐位相同。"""
    bad = []
    for k in ad.INSTR:
        for e in (0, 4, 6, 9):
            a, b = play(ad.task(HERE, STOP, k, e)), play(dict(ad.task(HERE, STOP, k, e), way=ALIGN), cls=Zero)
            d = [x for x in a if x != "meta" and a[x].tobytes() != b[x].tobytes()] + [x for x in ("feeds", "samples", "first", "finish", "layer") if a["meta"][x] != b["meta"][x]]
            say(bad, f"#{k} {e} 号：")(not d and len(a["meta"]["moves"]) > 0, f"和只停的不同 {d}")
    for t in ad.tasks("old"):
        d = st.same_as_old(play(t, raw=True), play_old(t))
        say(bad, f"{t['file']}：")(not d, f"现在，和没有这一层时不同 {d}")
    return bad


class Script(World):
    """手照命令走；东西的高度、开度、爪子都照剧本，n = 走过几个任务步。桌面高 0：高度不带舍入。won：从第几步起谓词成立。"""

    def __init__(self, high, grip, wide, rate=1.0, won=10 ** 9):
        super().__init__(9, rate, plain=True)
        self.high, self.say_grip, self.wide, self.won = high, grip, wide, won

    def _state(self):
        s = super()._state()
        s["obj_pos"][0, 2] = self.high(self.x)
        s["gripper_qpos"] = np.array([0.5, -0.5]) * self.wide(self.x)
        return s

    shake = still = 0                                               # 停下以后的头几步，手还在上下抖

    def step(self, cmd):
        self.still = self.still + 1 if cmd[6] == 0 else 0
        super().step(cmd)
        if 0 < self.still <= self.shake:
            self.p[2] += 0.0015 * (-1) ** self.still
        return self._state()

    def touch(self):
        return []

    def check(self, goal):
        return bool(ps.GOALS.index(goal) == self.k and self.x >= self.won)

    try_check = check


class Reader:
    """爪子照剧本，别的是随机流取的小数。"""

    def __init__(self, world):
        self.w = world

    def predict_action(self, obs, generator=None):
        import torch
        a = 0.1 * torch.randn((1, 8, 7), generator=generator)
        a[0, :, -1] = torch.tensor([self.w.say_grip(self.w.x + i + 1) for i in range(8)])
        return {"action": a}


def steps_(*pairs):
    """((从第几步起, 值), …) → 函数。"""
    return lambda n: [v for s, v in pairs if s <= n][-1]


UP, SHUT, LOW, TINY = 0.05, steps_((0, -1.0), (5, 1.0)), 0.0, np.nextafter
EDGES = (                                                           # 名字，高度，爪子，开度，手快慢，几步起成立，第二次该在第几个任务步以后停
    ("满 8 步", steps_((0, 0), (8, UP)), SHUT, 0.02, 1, None, 16), ("差一步不到 8 步", steps_((0, 0), (9, UP)), SHUT, 0.02, 1, None, 24),
    ("边界上正好升到 8 厘米", steps_((0, 0), (13, UP), (16, 0.08)), SHUT, 0.02, 1, None, 16), ("边界上差一点点不到 8 厘米", steps_((0, 0), (13, UP), (16, TINY(0.08, 0))), SHUT, 0.02, 1, None, 24),
    ("早就升到过 8 厘米，又低了一点", steps_((0, 0), (13, 0.08), (14, UP)), SHUT, 0.02, 1, None, 16), ("正好 3 厘米不算拿起来", steps_((0, 0), (8, 0.03), (17, TINY(0.03, 1))), SHUT, 0.02, 1, None, 32),
    ("满 8 步时已经张了爪", steps_((0, 0), (10, UP)), steps_((0, -1.0), (5, 1.0), (18, -1.0)), 0.02, 1, None, None), ("张过爪，又合上", steps_((0, 0), (10, UP)), steps_((0, -1.0), (5, 1.0), (18, -1.0), (27, 1.0)), 0.02, 1, None, 40),
    ("等边界的时候掉了", steps_((0, 0), (10, UP), (14, 0.01)), SHUT, 0.02, 1, None, None), ("拿起来又掉、再拿起来", steps_((0, 0), (10, UP), (14, 0.01), (20, UP)), SHUT, 0.02, 1, None, 32),
    ("掉到正好 1.5 厘米，算掉了", steps_((0, 0), (8, UP), (12, 0.015), (13, UP)), SHUT, 0.02, 1, None, 24), ("比 1.5 厘米高一点点，不算", steps_((0, 0), (8, UP), (12, TINY(0.015, 1)), (13, UP)), SHUT, 0.02, 1, None, 16),
    ("开度正好 2 毫米，算拿着", steps_((0, 0), (8, UP)), SHUT, 0.002, 1, None, 16), ("开度不到 2 毫米，重新等", steps_((0, 0), (8, UP)), SHUT, 0.0019, 1, None, None),
    ("40 步没到位", steps_((0, 0), (8, UP)), SHUT, 0.02, 0.2, None, 16), ("一直没拿起来", steps_((0, 0), (8, 0.02)), SHUT, 0.02, 1, None, None),
    ("做成那一步正好该停：不停了", steps_((0, 0), (8, UP)), SHUT, 0.02, 1, 7, None), ("晚一步做成：照停", steps_((0, 0), (8, UP)), SHUT, 0.02, 1, 8, 16))


def edges():
    """边上的情形照剧本走，第二次停在第几步是手算的；手还在抖就等它停稳。正好 8 厘米、满 8 步、那时已经张了爪、等边界的时候掉了、掉了又拿起来、40 步没到位、一直没拿起来、回合正好在那一步结束。"""
    bad = []
    for name, high, grip, wide, rate, won, want in EDGES:
        for w in (STOP, ALIGN):
            world = Script(high, grip, lambda n, wide=wide: wide, rate, won or 10 ** 9)
            r, ok = play(ad.task(HERE if w == STOP else GOAL, w, 9, 1), world, Reader(world)), say(bad, f"{name}，{w}：")
            m = r["meta"]["moves"]
            ok([x["which"] for x in m] == [THING, GOAL][:1 if want is None else 2], f"挪了 {len(m)} 次")
            ok(want is None or len(m) == 2 and m[1]["step"] - m[0]["held"] == want, f"第二次停在第 {m[-1]['step'] - m[0]['held']} 个任务步以后，应为 {want}")
            x = st.one_check(r, fresh()) + feeds(r)
            ok(not x, f"{x[:2]}")
            ok(all(ad.LEAST <= y["held"] <= ad.MOST for y in m), "停的步数不在 20～40")
            if rate < 1 and w == ALIGN:
                ok(m[1]["held"] == ad.MOST and not m[1]["near"] and np.linalg.norm(np.subtract(m[1]["want"], m[1]["got"])) > 0.002, f"40 步没到位的 {m}")
    for w, n, want in ((STOP, 0, 20), (STOP, 25, 26), (ALIGN, 25, 26), (STOP, 60, 40)):
        world = Script(steps_((0, 0), (8, UP)), SHUT, lambda n: 0.02)
        world.shake = n
        r = play(ad.task(HERE, w, 9, 1), world, Reader(world))
        x, m = st.one_check(r, fresh()) + feeds(r), r["meta"]["moves"]
        say(bad, f"手抖 {n} 步，{w}：")(not x and [y["held"] for y in m] == [want] * 2 and m[1]["near"] == (want < 40), f"停了 {[y['held'] for y in m]} 步，应为 {want}；{x[:2]}")
    return bad


def setting():
    """摆场景：没挪的平移 0；照次序取第一个过的，和用哪种做法无关；十个都不过报 NoPlace；高度变了、指令已经成立的不要；次序是先要抓的后目的地。"""
    bad, seen = [], []

    class Fussy(World):
        def shove(self, name, d):
            seen.append((name, d.copy()))
            self.turn = self.__dict__.get("turn", 0) + bool(d.any())
            super().shove(name, d)

        def beside(self, name):
            return {"table", "wall"} if name == pd.BOWL and self.turn == 1 else {"table"} if self.turn != 2 else set()

        def hold(self, n):
            s = super().hold(n)
            s["obj_pos"][0, 2] += 0.01 if self.turn == 3 else 0
            return s

        def check(self, goal):
            return self.turn == 4
    ok, t = say(bad), ad.task(GOAL, NOW, 7, 5)
    w = Fussy(7)
    p = al.place(w, t, ps.GOALS[7])
    p.reset(5, seed=t["seed"])
    ok([bool(x["why"]) for x in p.told["tries"]] == [True] * 4 + [False] and [x["angle"] for x in p.told["tries"]] == table()[7, 5, 1, :5].tolist(), f"试过的 {p.told['tries']}")
    ok([a for a, _ in seen] == [pd.CHEESE, pd.BOWL] * 5 and all(not d.any() for a, d in seen if a == pd.CHEESE) and all(abs(np.linalg.norm(d) - 0.05) < 1e-12 for a, d in seen if a == pd.BOWL), "平移的次序或大小")
    for k in ad.INSTR:
        seen.clear()
        al.place(Fussy(k), ad.task(HERE, ALIGN, k, 5), ps.GOALS[k]).reset(5, seed=1)
        ok([a for a, _ in seen] == list(ad.loose(k)) and not any(d.any() for _, d in seen), f"#{k} 原位也要各平移 0：{seen}")
    try:
        al.place(World(1), ad.task(THING, NOW, 1, NOWHERE[0]), ps.GOALS[1]).reset(0, seed=ad.task(THING, NOW, 1, NOWHERE[0])["seed"])
        ok(False, "十个都不过，却没有报")
    except al.NoPlace as x:
        ok(not st.lost_check(json.loads(json.dumps(x.told)), table(), 1, THING, NOWHERE[0]), "挪不成的说明")
    return bad


# ======================================================================
# 数法
# ======================================================================
def toy(k=9, T=100, close=20, lift=30, leave=60, held=(), robot=(), fingers=(), drop=None, own=None, d=(0.0, 0.0), pace=1e-3, stops=(), end=None):
    """手写的一个记录：手在第 s 行的位置 = d × s × pace；东西和手差一点。stops：[(第几个环境步以后停, 停几步)]。held、robot、fingers：手里的东西、机器人（手臂）碰目的地、手指碰要抓的，环境步从 1 数。"""
    j, D = ad.JOBS[k], np.array([*d, 0.0])
    s = np.arange(T + 1)[:, None]
    P, O = D * s * pace, np.zeros((T + 1, 4, 3))
    i, g = OBJECTS.index(j.thing), OBJECTS.index(j.goal)
    O[:, g, :2] = 0.0
    O[:, i] = D * s * pace * 2
    O[:, i, 2] = np.where((s[:, 0] >= (lift or T + 1)) & (s[:, 0] < (leave or T + 1)), 0.05, 0.0)
    if drop:                                                        # (第几行, 离开手多远)
        O[drop[0], i, 0] += drop[1]
    c = np.full((T, 7), 0.0)
    c[:, 6] = -1.0
    c[(close or T + 1) - 1: (leave or T + 1) - 1, 6] = 1.0
    hold = np.zeros(T, int)
    for a, n in stops:
        hold[a: a + n] = np.arange(1, n + 1)
        c[a: a + n, 6] = 0
    names = ["table", "gripper0_leftfinger", "robot0_link7", *map(main_, OBJECTS), "mount0_base"]
    at = names.index
    rows = sorted({(x - 1, at("robot0_link7"), at(main_(j.goal))) for x in robot} | {(x - 1, at("gripper0_leftfinger"), at(main_(j.thing))) for x in fingers} | {(x, at("robot0_link7"), at("table")) for x in range(0, T, 9)})
    other = main_(j.thing if j.goal == pd.BOWL else j.goal)
    mask = np.zeros((T, 3), np.uint32)
    mask[:, 0], mask[[x - 1 for x in fingers], 2] = 1, 1
    mask[[x - 1 for x in held], 1] = 1 << 7
    y = np.zeros(T, np.int8)
    if own:
        y[own - 1:] = 1
    y[hold > 0] = -1
    if end is not None:
        O[-1, i, :2] = end
    return {"action_cmd": c, "state_eef_pos": P, "state_obj_pos": O, "state_obj_quat": np.tile([0, 0, 0, 1.0], (T + 1, 4, 1)), "state_site_pos": np.zeros((T + 1, 7, 3)), "held": hold, "task": np.cumsum(hold == 0), "own": y, "contact_bodies": np.array(["table", other, "gripper0_leftfinger"]), "contact_mask": mask,
            "cap_bodies": np.array(names), "cap_contact_step": np.array([r[0] for r in rows]), "cap_contact_body": np.array([r[1:] for r in rows], np.int16), "meta": {"instr": k, "state_objects": list(OBJECTS), "state_sites": list(SITES), "moves": []}}


def move(rec, k, what, d):
    """把目的地（或要抓的）整局挪 d。"""
    i = OBJECTS.index(ad.JOBS[k].goal if what == GOAL else ad.JOBS[k].thing)
    rec["state_obj_pos"][:, i, :2] += d
    return rec


def counting():
    """数法的手算例子：两局的手走得快慢不同，G 的数一看就知道取的是哪一行。共同步、对调不变、四件事各当一次最早、停着碰到算哪一步、没进去的几种原因、没做成的四样、倾斜、碰倒、判据和读法的线。"""
    bad, d = [], np.array([0.03, 0.04])
    ok = say(bad, "共同步：")
    # 挪了的手在第 s 行 = d × s/1000，原位的手 = −d × s/100：G = s新/1000 + s原/100
    G = lambda n, h, what="common", k=9, way=NOW: (lambda a, b: st.pair_of(a, b, st.facts(a), st.facts(b), GOAL, way)[what])(move(toy(k, d=d, **n), k, GOAL, d), toy(k, d=-d, pace=1e-2, **h))
    near = lambda x, y: not isinstance(x, str) and abs(x - y) < 1e-9
    at = lambda n: n / 1000 + n / 100
    for k in (7, 9):
        ok(near(G({}, {}, k=k), at(59)), f"#{k} 都在第 60 步张爪：取第 59 步")
        ok(near(G({"held": (45, 50)}, {}, k=k), at(44)) and near(G({}, {"held": (45, 50)}, k=k), at(44)), f"#{k} 手里的东西先碰着，对调也一样")
        ok(near(G({"robot": (41,)}, {"held": (45,)}, k=k), at(40)) and near(G({"held": (45,)}, {"robot": (41,)}, k=k), at(40)), f"#{k} 手臂先碰着")
        ok(near(G({"leave": 50}, {"leave": 70}, k=k), at(49)) and near(G({"leave": 70}, {"leave": 50}, k=k), at(49)), f"#{k} 谁先张爪")
        ok(G({"robot": (10,)}, {}, k=k) == G({}, {"held": (10,)}, k=k) == st.EARLY, f"#{k} 提起来以前就碰过，不收")
        ok(near(G({}, {"fingers": range(25, 60)}, k=k), at(59)), f"#{k} 手指碰着要抓的，不算碰目的地")
    ok(near(G({"held": (31,)}, {}), at(30)) and G({"held": (30,)}, {}) == st.EARLY and G({"held": (31,)}, {"lift": 31}) == st.EARLY, "共同步正好是提起来那一步，收；早一步，不收；看两局里晚的那个")
    ok(G({"close": None, "lift": None, "leave": None}, {}) == st.NO_LIFT and G({}, {"leave": None}) == st.NO_OPEN and G({"lift": None}, {"leave": None}) == st.NO_LIFT, "没提起来、没张过爪")
    ok(near(G({"leave": 50}, {"leave": 70}, "hand"), 49 / 1000 + 69 / 100) and near(G({"leave": 50}, {"leave": 70}, "thing"), 2 * (49 / 1000 + 69 / 100)), "张爪以前：各取各的")
    ok(near(G({"end": 0.5 * d}, {"end": (0.0, 0.0)}, "land"), 0.5), "落点取最后一行")
    ok(near(G({"lift": 45}, {"lift": 30}, "eighth"), at(38)) and G({"T": 37}, {"lift": 30}, "eighth") == st.SHORT_OF, "第 8 步只用原位定时")
    # 停着的时候
    r = toy(stops=((0, 20), (60, 25)), T=150, close=50, lift=55, leave=110, held=(70, 100))
    f = st.facts(r)
    ok(st.clock(r, [1, 20, 21, 60, 61, 85, 86]).tolist() == [1, 1, 1, 40, 41, 41, 41] and f["held hit"] == 41 and f["still hit"] and st.row_at(r, 40) == 60 and st.row_at(r, 41) == 86 and st.row_at(r, 0) == 0, "停着碰到，算在下一个任务步；任务步的状态取做完那一行")
    ok(near(G({"stops": ((0, 20), (60, 25)), "T": 150, "close": 50, "lift": 55, "leave": 110, "held": (70,)}, {"T": 150, "lift": 38, "leave": 90}, way=ALIGN), 60 / 1000 + 40 / 100), "对准的共同步：任务步相同，环境步各找各的")
    ok = say(bad, "合爪的 G：")
    c = lambda n, h: (lambda a, b: st.pair_of(a, b, st.facts(a), st.facts(b), THING, NOW)["close"])(move(toy(d=d, **n), 9, THING, d), toy(d=-d, pace=1e-2, **h))
    ok(near(c({"close": 20}, {"close": 26}), 19 / 1000 + 25 / 100) and c({"close": None, "lift": None, "leave": None}, {}) == st.NO_CLOSE, "两局各取第一次合爪以前")
    # 一支一份
    ok = say(bad, "一支一份：")
    kind = lambda **kw: st.facts(toy(**kw))["kind"]
    off, on = (40, 0.081), (40, 0.079)
    ok((kind(lift=None), kind(drop=off), kind(), kind(leave=None), kind(own=70), kind(drop=off, own=70), kind(drop=(61, 0.2)), kind(drop=on)) == (*st.KINDS, None, None, "放偏了", "放偏了"), "没做成的四样")
    ok(st.facts(toy(drop=off, own=70))["fell"] and not st.facts(toy())["fell"], "掉过")
    r = toy()
    r["state_obj_pos"][-1, 1, 0], r["state_obj_quat"][-1, 2] = 0.02, Rotation.from_euler("xyz", [0, 31, 77], degrees=True).as_quat()
    ok(st.facts(r)["bump"] == [pd.CHEESE, pd.BOTTLE], "挪了 2 厘米、倒了")
    r["state_obj_pos"][-1, 1, 0], r["state_obj_quat"][-1, 2] = 0.0199, Rotation.from_euler("z", 80, degrees=True).as_quat()
    ok(st.facts(r)["bump"] == [], "不到 2 厘米、只绕竖直转，不算")
    r = toy()
    r["state_obj_pos"][-1, 3, 0] = 0.05
    ok(st.facts(r)["bump"] == [] and abs(st.facts(r)["pushed"] - 50) < 1e-9, "目的地自己挪了另列")
    # 判据的手算例子：每条 20 个编号，有两个挪不成
    ok = say(bad, "判据：")
    one = lambda x: None if x is None else {"success": x}
    rows = [{"instr": k, "episode": e, "start": e % ad.STARTS, "arms": {arm(THING, ALIGN): None if e in (3, 8) else one(e % 2 == 0), arm(HERE, NOW): one(True)}, "pairs": {}} for k in (1, 2) for e in range(20)]
    c = st.contrast(rows, arm(THING, ALIGN), arm(HERE, NOW), st.picks(), (1, 2), 200)
    ok((c["n"], c["a"], c["b"], c["lost"], c["won"], c["exact"]) == (36, 18, 36, 18, 0, [-1, 2]), f"挪不成的不进分母 {c['n'], c['a'], c['exact']}")
    ok(st.contrast(rows, arm(THING, ALIGN), arm(HERE, NOW), st.picks(), (1, 2), 10)["n"] == 16 and st.contrast(rows, arm(THING, ALIGN), arm(HERE, NOW), st.picks(), (1, 9), 10) is None, "只用前几个编号；有一条一对都没有就不算")
    P = [{"instr": 9, "episode": e, "start": e % 50, "arms": {}, "pairs": {arm(GOAL, NOW): {"common": st.EARLY if e >= 60 else 0.1}}} for e in range(100)]
    x = st.follow(P, 9, GOAL, NOW, "common", st.picks())
    ok((x["all"], x["n"], x["starts"], x["out"]) == (100, 60, 50, {st.EARLY: 40}) and abs(x["mean"] - 0.1) < 1e-12, f"没进去的不记成 0 {x}")
    g = lambda lo, hi, n=60, s=30: st.read_g({"n": n, "starts": s, "ci": [lo, hi]})
    ok([g(-0.1, 0.19), g(-0.1, 0.2), g(0.31, 0.5), g(0.3, 0.5), g(-0.3, -0.01), g(0.0, 0.1, 49), g(0.0, 0.1, 60, 24)] == ["正向跟随弱", "说不清", "正向跟随强", "说不清", "正向跟随弱；反着走", *["不到 50 对或者 25 个起点，不判"] * 2], "第 1 问的线")
    return bad


@cache
def _old():
    return ar.old_places(Config())


def places():
    """老地方：从训练那 48 条示教另算，和写死的差不到 0.01 毫米。"""
    return ar.places_check(_old())[0]


CHECKS = (("挪一样，三种做法走一遍", straight), ("乱一点的世界", messy), ("强制成 0，和只停一样", zeros), ("边上的情形", edges), ("摆场景", setting), ("数法", counting), ("老地方", places))


# ======================================================================
# 起点：j 的补充，完整的例子
# ======================================================================
HERD = (*((9, s + 50 * i) for s in LEANING for i in range(4)), (9, 3), (7, 21), (1, 21))      # #9 起点 6、21 的 8 个编号；别的起点；别的指令的 21 号


@cache
def herd():
    """{(指令, 编号): {支: 记录}}，编号该有的几支都齐。"""
    return {x: team(*x)[0] for x in HERD}


def judge(edits=(), late=None):
    """把例子改几处，照正式的核法核起点 → (哪几条抓住的, 数得够不够)。edits：[((指令, 编号), 支, 怎么改)]；late：直接改“原来的 j 没过的”那张名单。"""
    H = {x: dict(R) for x, R in herd().items()}
    for x, w, f in edits:
        H[x][w] = {k: v.copy() if isinstance(v, np.ndarray) else json.loads(json.dumps(v)) for k, v in H[x][w].items()} if H[x][w] is herd()[x][w] else H[x][w]
        f(H[x][w])
    bad, old, notes, n, want = [], [], [], Counter(), Counter()
    for (k, e), R in H.items():
        got = st.start_check(R, {}, k, e)
        many, out = st.shut_out(R, {w: st.facts(r) for w, r in R.items()}, k, e)
        n.update(got["n"], **{"进不了共同步": many})
        want.update({x: v for x, v in st.owed(k, e, ()).items() if x.startswith("起点") or x in ("进不了共同步", "碗的 13 个数")})
        bad, old, notes = bad + got["bad"] + out, old + got["old"], notes + got["notes"]
    many, out = st.same_bowl(notes)
    n["碗的 13 个数"] = many
    bad += out + st.exact_eight(late(old) if late else old)
    return sorted({re.search("［(.+?)］", x).group(1) for x in bad}), +n == +want


def start_faults():
    """[(弄错了什么, 改哪几处, 该是哪一条抓住, 直接改名单的)]。跨布局的几样，同一个布局的两种做法一起错。"""
    plus, tiny = lambda v: lambda x: x + v, lambda x: np.nextafter(x, np.inf)
    col = lambda o, what, i=0: ("flat", (0, st.COLS[o, what][0] + i))
    obj = lambda key, o, i=0: (f"state_obj_{key}", (0, OBJECTS.index(o), i))

    def put(*spots, how):
        def f(r):
            for key, at in spots:
                r[key][at] = how(r[key][at])
        return f

    def turned(r):                                                  # 碗再歪 4 度
        q = (Rotation.from_rotvec([0, np.radians(-4), 0]) * Rotation.from_quat(r["state_obj_quat"][0, 0])).as_quat()
        r["state_obj_quat"][0, 0], r["flat"][0, 13:17] = q, q[[3, 0, 1, 2]]

    def apart(r):                                                   # 碗和盘子从头到尾没碰过
        r["contact_mask"][:, r["contact_bodies"].tolist().index(main_(pd.PLATE))] = 0
    both = lambda k, e, f, a=GOAL: [((k, e), arm(a, w), f) for w in (NOW, ALIGN)]
    every = lambda s, f: [x for i in range(4) for x in both(9, s + 50 * i, f)]      # 同一个起点的 8 局一起错
    five = lambda k, e, f: [((k, e), w, f) for w in ad.arms(k, e)]
    as32 = lambda *keys: lambda r: r.update({k: r[k].astype(np.float32) for k in keys})
    B, C, D = pd.BOWL, pd.CHEESE, "补充，一字不差"
    third = lambda f: both(9, 3, f)
    return (("起点 21，奶酪速度差 1e-11", both(9, 21, put(col(C, "速度"), how=plus(1e-11))), "补充，五样"), ("起点 21，奶酪朝向差 1e-11", both(9, 21, put(col(C, "朝向", 1), obj("quat", C), how=plus(1e-11))), "补充，五样"),
            ("起点 21，奶酪朝向差 1e-11，只在仿真状态里", both(9, 71, put(col(C, "朝向", 1), how=plus(1e-11))), "补充，五样"), ("起点 21，酒瓶朝向差 1e-11，只在记录里", both(9, 71, put(obj("quat", pd.BOTTLE), how=plus(1e-11))), "补充，五样"),
            ("起点 21，手臂速度差 1e-11", both(9, 121, put(col(None, "手臂手指速度", 2), how=plus(1e-11))), "补充，五样"), ("起点 21，奶酪位置差末位", both(9, 21, put(col(C, "位置"), obj("pos", C), how=tiny)), D), ("起点 21，手臂关节差末位", both(9, 21, put(col(None, "手臂关节", 3), how=tiny)), D),
            ("起点 21，手的观测差末位", both(9, 21, put(("state_eef_pos", (0, 1)), how=tiny)), D), ("起点 21，标记点差末位", both(9, 21, put(("state_site_pos", (0, 2, 1)), how=tiny)), D), ("起点 21，gripper_action_start 差末位", both(9, 21, put(("gripper_action_start", (0,)), how=tiny)), D),
            ("起点 21，抽屉速度差 1e-16", both(9, 171, put(col(None, "设施速度"), how=plus(1e-16))), D),
            ("起点 21，碗多挪 3 毫米", every(21, put(col(B, "位置"), obj("pos", B), how=plus(0.003))), "补充，碗的限度"), ("起点 21，碗多转 4 度", every(21, turned), "补充，碗的限度"), ("起点 21，仿真状态里的碗多挪 3 毫米", every(21, put(col(B, "位置"), how=plus(0.003))), "补充，碗的限度"),
            ("8 局里有一个编号，碗的速度不同", both(9, 121, put(col(B, "速度"), how=tiny)), "补充，同一个起点的碗"), ("8 局里只有一局，碗的速度不同", both(9, 121, put(col(B, "速度"), how=tiny))[:1], "补充，同一个起点的碗"),
            ("原位起始时碗没挨着盘子", [((9, 21), arm(HERE, NOW), lambda r: r["meta"]["placed"].update(beside={o: [] for o in r["meta"]["placed"]["beside"]}))], "补充，碗没挨着"),
            ("原位第一步碗没碰着盘子", [((9, 21), arm(HERE, NOW), put(("contact_mask", (0, slice(None))), how=lambda x: x * 0))], "补充，进不了共同步"), ("从头到尾没碰过，进了共同步", [((9, 71), arm(a, NOW), apart) for a in (HERE, GOAL)], "补充，进不了共同步"),
            ("起点 6，奶酪速度差 1e-16", both(9, 6, put(col(C, "速度"), how=plus(1e-16))), D), ("别的起点，碗差末位", third(put(col(B, "位置"), obj("pos", B), how=tiny)), D), ("别的起点，奶酪速度差 1e-16", third(put(col(C, "速度"), how=plus(1e-16))), D),
            ("#7 挪目的地的 21 号，酒瓶速度差 1e-16", both(7, 21, put(col(pd.BOTTLE, "速度"), how=plus(1e-16))), D), ("#1 挪要抓的 21 号，奶酪速度差 1e-16", both(1, 21, put(col(C, "速度"), how=plus(1e-16)), THING), D),
            ("0 变成 −0", third(put(col(None, "设施关节"), how=lambda x: -x)), D), ("五支都有同样的 NaN", five(9, 3, put(col(None, "设施速度"), how=lambda x: np.nan)), "补充，类型或坏数"), ("被挪的那样自己有 NaN", third(put(col(pd.PLATE, "速度"), how=lambda x: np.nan)), "补充，类型或坏数"),
            ("仿真状态换成 float32", third(as32("flat")), "补充，类型或坏数"), ("五支的仿真状态都换成 float32", five(9, 3, as32("flat")), "补充，类型或坏数"), ("设施换成 float32", third(as32("fixture_pos")), "补充，类型或坏数"),
            ("同布局两种做法差末位", third(put(col(C, "速度"), how=tiny))[1:], "同布局"), ("同布局两种做法，盘子差末位", both(9, 21, put(col(pd.PLATE, "速度"), how=tiny))[1:], "同布局"), ("原位三支差末位", [((9, 3), arm(HERE, STOP), put(col(C, "速度"), how=tiny))], "原位几支"),
            ("原来的 j，没过的多一份", third(put(obj("quat", C), how=tiny)), "原来的 j"), ("原来的 j，没过的少一个编号", both(9, 171, lambda r: r["state_obj_quat"].__setitem__((0, slice(1, 3)), [0, 0, 0, 1.0])), "原来的 j"), ("原来的 j，有一个编号酒瓶没有差", both(9, 71, lambda r: r["state_obj_quat"].__setitem__((0, 2), [0, 0, 0, 1.0])), "原来的 j"),
            ("原来的 j，名单多一份", (), "原来的 j", lambda old: [*old, (9, 6, arm(GOAL, NOW), old[0][3])]), ("原来的 j，名单少一份", (), "原来的 j", lambda old: old[1:]), ("原来的 j，换掉一份，总数还是 8", (), "原来的 j", lambda old: [*old[1:], (9, 3, *old[0][2:])]),
            ("原来的 j，有一份的原因换成手", (), "原来的 j", lambda old: [(*old[0][:3], ["state_eef_pos"]), *old[1:]]), ("原来的 j，有一份奶酪的位置也差", (), "原来的 j", lambda old: [(*old[0][:3], [(C, 1e-13, 1e-15), old[0][3][1]]), *old[1:]]))


def one_start(i):
    """第 i 种；−1 = 没有弄错的。→ (哪几条抓住的, 数得够不够)"""
    return judge() if i < 0 else judge(*(lambda x: (x[1], x[3] if len(x) > 3 else None))(start_faults()[i]))


def starts(pool):
    """→ (过不过, 说明)。没有弄错的一个问题都没有；弄错的都由该抓的那一条抓住，跨布局的不能先被“同布局”“原位几支”抓住；哪一种都没有因此少核。"""
    F, bad = start_faults(), []
    clean, *got = pool.map(one_start, range(-1, len(F)), chunksize=4)
    own = ("同布局", "原位几支")
    if clean != ([], True):
        bad.append(f"没有弄错的，却报 {clean}")
    for (name, edits, rule, *_), (by, enough) in zip(F, got):
        alone = len({w for _, w, _ in edits}) != 1                  # 只改一支的，本来就该被那两条抓住
        bad += [f"{name}：抓住的是 {by}"] if rule not in by or alone and set(by) & set(own) else []
        bad += [f"{name}：有的没有核完"] if not enough else []
    return not bad, f"#9 起点 6、21 的 8 个编号五支齐全，另加 #9 的 3 号、#7 和 #1 的 21 号；没有弄错的一个问题都没有。弄错 {len(F)} 种，没查对的 {bad or 0}。各由哪条抓住：" + "；".join(f"{name} → {' + '.join(by) or '没有'}" for (name, *_), (by, _) in zip(F, got))


# ======================================================================
# 每条规矩故意弄错一次
# ======================================================================
swap = lambda name, f: lambda: mock.patch.object(al.Align, name, f(getattr(al.Align, name)))
stat = lambda name, f: lambda: mock.patch.object(st, name, f(getattr(st, name)))


def _leak():
    """把人为挪了多少告诉了对准：偏差直接用挪动向量，东西本来摆得差多少它就不知道了。"""
    told, reset = {}, al.Placed.reset

    def tell(self, *a, **kw):
        told.clear()
        s = reset(self, *a, **kw)
        told[self.moved] = np.array(self.told["offset"])
        return s

    def measure(self, which, state):
        o = OBJECTS[self.thing] if which == THING else OBJECTS[self.goal[1][0]] if self.goal[0] == "obj_pos" else None
        return told.get(o, np.zeros(2))
    return mock.patch.multiple(al, Placed=type("Placed", (al.Placed,), {"reset": tell}), Align=type("Align", (al.Align,), {"measure": measure}))


def _mid(real):
    """不等一口做完就停。"""
    def f(self, state):
        keep, self.core.queue = self.core.queue, []
        try:
            real(self, state)
        finally:
            self.core.queue = keep
    return f


def _signed(real):
    def f(self, voided):
        real(self, voided)
        if self.way == ALIGN:
            p, q = self.pose
            b, w = np.array(self.moves[-1]["before"]), np.array(self.moves[-1]["want"])
            self.pose = np.r_[b[:2] - w, p[2]], q
    return f


def _greedy(real):
    """第二次忘了减第一次已经挪的。"""
    def f(self, voided):
        keep, self.shift = self.shift, np.zeros(2)
        real(self, voided)
        self.shift = keep
    return f


def _dress(what):
    def make(real):
        def f(self, frame):
            g = real(self, frame)
            if what == "goal":
                key, rows = self.goal
                g[key][rows, :2] = frame[key][rows, :2]
            elif what == "thing":
                g["obj_pos"][self.thing, :2] = frame["obj_pos"][self.thing, :2]
            elif what == "rest":
                for i in set(range(4)) - {self.thing, *(self.goal[1] if self.goal[0] == "obj_pos" else ())}:
                    g["obj_pos"][i, :2] -= self.shift
            elif what == "history":                                 # 把真的历史也改了
                for k in frame:
                    frame[k][...] = g[k]
            return g
        return f
    return make


def _early(real):
    """没拿起来就挪第二次：合上爪、一口做完就停。"""
    def f(self, state):
        if self.grip > 0 and not self.core.queue:
            self.pause()
    return f


def _open(real):
    """挪的时候张着爪。"""
    def f(self):
        from cerebel.protocols import EefDelta
        cmd = real(self)
        return EefDelta(dpos=cmd.dpos, drot=cmd.drot, gripper=-1.0) if self.own else cmd
    return f


def _stale(real):
    """第二次挪的时候，目的地没有再量一次。"""
    def f(self, which, state):
        if which == GOAL and getattr(self, "left", None) == [GOAL]:
            return self.off[GOAL]
        return real(self, which, state)
    return f


def _other_way(real):
    def place(scene, task, goal):
        return real(scene, dict(task, episode=task["episode"] + 1) if task["way"] == ALIGN else task, goal)
    return place


def _after_lift(real):
    """接触只从提起来以后查。"""
    def f(rec, k):
        lift = st.first_if((rec["action_cmd"][:, 6] > 0) & (st.rise(rec)[1:] > ad.LIFT)) or 10 ** 9
        return tuple(x[x > lift] for x in real(rec, k))
    return f


def _wrong_column(real):
    """奶酪碰碗去找碗那一列：碗自己那一列里没有。"""
    def f(rec, k):
        names = rec["contact_bodies"].tolist()
        other = f"{ad.JOBS[k].goal}_main" if not ad.JOBS[k].sites else ""
        return np.flatnonzero(rec["contact_mask"][:, names.index(other)]) + 1 if other in names else np.zeros(0, int), real(rec, k)[1]
    return f


def _as_zero(real):
    """量不出来的记成了 0。"""
    def f(rows, k, layout, way, what, pick):
        a = arm(layout, way)
        return real([dict(r, pairs={**r["pairs"], a: {x: 0.0 if isinstance(v, str) and x == what else v for x, v in r["pairs"][a].items()}}) if a in r["pairs"] else r for r in rows], k, layout, way, what, pick)
    return f


def _own_events(real):
    """拿各自事件的状态当共同步。"""
    def f(new, here, a, b, layout, way):
        x = real(new, here, a, b, layout, way)
        return dict(x, common=x["common"] if isinstance(x["common"], str) else x["hand"]) if "common" in x else x
    return f


def _counted(real):
    """挪不成的编号算进了分母。"""
    return lambda rows, *a: real([dict(r, arms={w: x or {"success": False} for w, x in r["arms"].items()}) for r in rows], *a)


FAULTS = (                                                          # (弄错的规矩, 怎么弄错)；前 18 种是设计第 6 节第 9 条列的
    ("记账用想要的", swap("account", lambda real: lambda self, want, got: want)), ("把人为挪了多少告诉了对准", _leak), ("停在一口中间，扔了动作", swap("watch_lift", _mid)), ("方向反了", swap("_pause", _signed)), ("第二次忘了减第一次的", swap("_pause", _greedy)),
    ("目的地没有挪回去", swap("dress", _dress("goal"))), ("要抓的没有跟着减", swap("dress", _dress("thing"))), ("别的东西也减了", swap("dress", _dress("rest"))), ("没拿起来就挪第二次", swap("watch_lift", _early)), ("挪的时候张了爪", swap("act", _open)), ("把真的历史也改了", swap("dress", _dress("history"))),
    ("两种做法挪的方向不同", lambda: mock.patch.object(al, "place", _other_way(al.place))), ("挪不成的编号算进了分母", stat("won", _counted)),
    ("老地方用了测试的起点", lambda: mock.patch.dict(ad.JOBS, {k: j._replace(old=tuple(ad.mm(*v) for v in TEST_STARTS[k])) for k, j in ad.JOBS.items()})),
    ("接触只从提起来以后查", stat("hits", _after_lift)), ("奶酪碰碗找错了列", stat("hits", _wrong_column)), ("量不出来的记成了 0", stat("follow", _as_zero)), ("拿各自事件的状态当共同步", stat("pair_of", _own_events)),
    ("第二次没有再量目的地", swap("measure", _stale)), ("正好 8 厘米不算", lambda: mock.patch.object(al, "HIGH", float(np.nextafter(ad.HIGH, 1)))), ("满 9 步才算", lambda: mock.patch.object(al, "WAIT", 9)), ("停满 40 步还不走", lambda: mock.patch.object(al, "MOST", 60)), ("到位不看手停没停稳", lambda: mock.patch.object(al, "SLOW", 1.0)), ("到位不看离目标多远", lambda: mock.patch.object(al, "NEAR", 1.0)), ("不满 20 步就走", lambda: mock.patch.object(al, "LEAST", 10)))


def caught(i):
    """弄错第 i 种 → {哪条检查: (问题几个, 第一个)}。跑到报错的单列，不算查出。"""
    out, broke = {}, []
    with FAULTS[i][1]():
        for name, f in CHECKS:
            try:
                bad = f(8) if f is messy else f()
            except Exception as e:
                broke.append(f"{name}：{type(e).__name__}：{e}")
                continue
            if bad and not (f is messy and len(bad) == 1 and "没走到" in bad[0]):
                out[name] = (len(bad), str(bad[0])[:200])
    return out, broke


def run_check(name):
    return name, dict(CHECKS)[name]()


def items(jobs=None):
    """→ [(名称, 过不过, 看到了什么)]。"""
    with Pool(jobs or min(14, os.cpu_count()), initializer=syn._threads) as pool:
        a, b = pool.imap(run_check, [n for n, _ in CHECKS], chunksize=1), pool.imap(caught, range(len(FAULTS)), chunksize=1)
        checks, faults = dict(a), list(b)
        ok, text = starts(pool)
    out = [(name, not checks[name], f"{(f.__doc__ or '').split(chr(10))[0].strip()}有问题的 {len(checks[name])} 个 {checks[name][:2] or ''}") for name, f in CHECKS]
    out.append(("起点：j 的补充，完整的例子，一样一样弄错", ok, text))
    missed = [FAULTS[i][0] for i, (x, _) in enumerate(faults) if not x]
    out.append(("每条规矩故意弄错一次，都查得出", not missed, f"{len(FAULTS)} 种，没查出的 {len(missed)} 种 {missed or ''}。各由哪条查出：" + "；".join(f"{FAULTS[i][0]} → {'、'.join(x) or '没有'}{'（另有报错）' if e else ''}" for i, (x, e) in enumerate(faults))))
    return out


def main():
    res = items()
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"J 的合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    main()
