"""接进流程（R）的合成检查和假记录（设计见 docs/gen2/in_flow.md 第 6 节第 13、14 条和登记），不开仿真。

    python -m cerebel.evaluation.inflow_synth
真的 runtime/follow.py、装配、传话、执行器、移位器、运行循环、逐步记录，P、N、J、gen2_feel、旧入口的接线也都是真的；场景和策略是假的。旧记录也由它造。
House   假世界：东西、炉口、柜顶、旋钮都在真的老地方附近；手照账的那套数走，可以差一点；会滑脱、拿不起来、被挡住；记录器要的那几样接口照真的来
Walker  只照老路走的假策略：只看喂进去的手和爪子、那句话，几乎不看东西在哪；动作里有随机流取的小数，喂错一点动作就变
检查    scenes 每一格、每种旧接线照正式的核法核；edges 边上的情形，哪一步该怎样都是手算的；chatter 随便乱说 600 局，什么都没偏，开关逐字节相同；saves 挪了的开着都成、关着都不成；owing 继续的头一步就合爪、张爪，补完还欠多少，两份统计程序和手算的比
弄错    MUTANTS 把源码改一处再跑，记的和跑的一致；DATA_FAULTS 是记录被改了；COUNT_FAULTS 是数法错了。每种写明该由哪一条抓住，跑到报错的不算
"""
import atexit
import contextlib
import json
import shutil
import tempfile
import types
from collections import Counter
from functools import cache
from pathlib import Path
from typing import NamedTuple
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.config import Config
from cerebel.control import LIBERO_OSC_ACTIONS
from cerebel.evaluation import again as ag
from cerebel.evaluation import again_design as gd
from cerebel.evaluation import align as al
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import entry_b as eb
from cerebel.evaluation import feel as fl
from cerebel.evaluation import follow_flow as ff
from cerebel.evaluation import inflow as nf
from cerebel.evaluation import inflow_design as nd
from cerebel.evaluation import inflow_stats as ft
from cerebel.evaluation import pause as pz
from cerebel.evaluation import pause_synth as ps
from cerebel.evaluation import stopgo as sg
from cerebel.evaluation import walk as wk
from cerebel.evaluation.align_design import GOAL, HERE, THING
from cerebel.evaluation.edge_synth import fresh as fresh_of
from cerebel.evaluation.entry_design import OTHERS
from cerebel.evaluation.entry_rig import teach
from cerebel.evaluation.handoff import Kit
from cerebel.evaluation.pickwait_design import STOVE, STOVE_GOAL
from cerebel.evaluation.redirect_design import GOAL as BOWL_GOAL
from cerebel.evaluation.redirect_design import TEXT

OFF, ON = nd.OFF, nd.ON
OBJECTS, SITES = ps.OBJECTS, ps.SITES
BOWL, CHEESE, BOTTLE, PLATE = ft.BOWL, ft.CHEESE, ft.BOTTLE, ft.PLATE
TEXTS = [{**OTHERS, **TEXT, 8: STOVE}[k] for k in range(11)]
GOALS = [{**BOWL_GOAL, 2: [["on", BOTTLE, ft.TOP]], 7: [["on", CHEESE, BOWL]], 8: STOVE_GOAL}.get(k) or [["做成", str(k)]] for k in range(11)]
KNOB, HOME = np.array([-0.17, 0.24, 0.93]), np.array([-0.207, 0.0, 1.172])
OLD = {BOWL: (-0.0900, -0.0004, 0.8982), CHEESE: (-0.0497, 0.1306, 0.9089), BOTTLE: (-0.2004, -0.0491, 0.8987), PLATE: (0.0486, -0.0192, 0.9023)}
SITE_AT = {ft.COOK: (-0.2602, 0.2102, 0.9050), "flat_stove_1_default_site": (-0.2502, 0.2102, 0.9000), ft.TOP: (0.0260, -0.2551, 1.1265)}
SIZE = {BOWL: 0.05, CHEESE: 0.02, BOTTLE: 0.03, PLATE: 0.07}
WIDE, SUB = 0.08, 25
VEC = {t: np.full(512, float(i), np.float32) for i, t in enumerate(TEXTS)}
BODIES = ("world", "table", "robot0_link7", "gripper0_right_gripper", "gripper0_leftfinger", "gripper0_rightfinger", *(f"{o}_main" for o in OBJECTS), "wooden_cabinet_1_cabinet_top", "wine_rack_1_main", "flat_stove_1_button")
CLASS = ("table", "palm", "finger_l", "finger_r", *OBJECTS, "wooden_cabinet_1", "wine_rack_1", "flat_stove_1", "robot")
CLASS_OF = {**{f"{o}_main": o for o in OBJECTS}, "world": "table", "table": "table", "robot0_link7": "robot", "gripper0_right_gripper": "palm", "gripper0_leftfinger": "finger_l", "gripper0_rightfinger": "finger_r", "wooden_cabinet_1_cabinet_top": "wooden_cabinet_1", "wine_rack_1_main": "wine_rack_1", "flat_stove_1_button": "flat_stove_1"}
REGIONS = {t: {"pos_mean": (HOME + 0.002 * np.array([np.sin(i), np.cos(i), 0])).tolist(), "rms_radius": 0.0143, "quat_mean_xyzw": Rotation.from_rotvec([3.08, 0.01 * i, 0.0]).as_quat().tolist()} for i, t in enumerate(TEXTS)}


# ======================================================================
# 假世界
# ======================================================================
class Sim:
    def __init__(self, w):
        self.model = types.SimpleNamespace(site_name2id=lambda name: 0)
        self.data = type("Data", (), {"site_xpos": property(lambda _: [w.p + w.lead])})()

    def step(self):
        pass


class Body:
    """scene.physics：逐步记录、摆场景、滑、读控制器的点要的那几样。"""

    def __init__(self, w):
        self.w, self.sim = w, w.sim
        self.model = types.SimpleNamespace(body_id2name=lambda i: BODIES[i])

    def flat_state(self):
        return self.w.flat()

    def gripper_action(self):
        return self.w.jaw.copy()

    def predicate_geometry(self, obj, site):
        return self.w.at[obj].copy(), self.w.site[SITES.index(site)].copy(), np.eye(3)

    def arm_controller(self):
        return types.SimpleNamespace(eef_name="手", goal_pos=self.w.goal.copy(), goal_ori=self.w.R.as_matrix())

    def translate_object(self, name, d):
        self.w.at[name] = self.w.at[name] + np.asarray(d, float)
        self.w.vel[name] = np.zeros(6)

    def contacts_of(self, name):
        return self.w.beside(name)


class Sham:
    """假的手臂记录：碰着什么由假世界给。"""

    def __init__(self, physics):
        self.w = physics.w

    def attach(self):
        self.w.touched = []

    def finish(self):
        T, rows = self.w.t - self.w.t0, sorted(set(self.w.touched))
        k = np.array(rows, np.int64).reshape(-1, 3)
        return {"cap_q": np.zeros((T, 7)), "cap_goal_ori": np.zeros((T, 3, 3)), "cap_ee_ori": np.zeros((T, 3, 3)), "cap_limit": np.zeros((T, 2, 2)), "cap_contact_step": k[:, 0], "cap_contact_body": k[:, 1:].astype(np.int16), "cap_contact_force": np.ones(len(k)), "cap_contact_subs": np.ones(len(k), np.int16), "cap_bodies": np.array(BODIES)}


class Subs:
    """scene.substeps：碗的接触表。每一步 25 个小拍，碰着的都算在第一拍。"""

    def __init__(self, w):
        self.w = w

    def arrays(self):
        T, hits = self.w.t - self.w.t0, sorted({(s, a, b) for s, a, b in self.w.touched_bowl})
        meta = np.array([(s, j, 1) for s in range(1, T + 1) for j in range(SUB)], int).reshape(-1, 3)
        ids = lambda name: (BODIES.index(name), CLASS.index(CLASS_OF[name]))
        rows = [((s - 1) * SUB, *ids(a), *ids(b)) for s, a, b in hits]
        k = np.array(rows, int).reshape(-1, 5)
        return {"meta": meta, "classes": CLASS, "contact_sub": k[:, 0], "contact_body": k[:, [1, 3]], "contact_class": k[:, [2, 4]]}


class House:
    """seed 定下这一局东西摆得有一点不一样，还有几样毛病。plain：什么都不偏，没有毛病。
    gain：手的总量差几成；stay：每步留着几成没走；slick：怎么都拿不起来；slips：拿起来以后第几步滑脱；stuck：放下以后手抬不起来；hand_moves：停着的时候手自己漂一点；snap：放在别处的东西自己回老地方（什么都没偏的那种世界用）；rub：合爪以前手把碗推开一点；tip：（哪样东西，从第几步，到第几步）歪倒或者被碰开，到时候又回来，第几步是空的就不回来；aside：{哪样东西: 开局另外偏多少 (x, y, z)}。hand_moves 给三个数就是朝那边漂；thin：从第几步到第几步，两指的读数看着像合严了；reach：手离东西多高以内就算碰着它，大的那种路上还会蹭着奶酪。"""
    control_spec, state_spec, settle_steps, name = LIBERO_OSC_ACTIONS, ps.SPEC, 10, "假的"
    substeps = property(Subs)
    physics = property(lambda self: self.body)

    def __init__(self, k=1, plain=False, gain=1.0, stay=0.6, slick=False, slips=None, stuck=False, hand_moves=0.0, snap=False, rub=0.0, tip=None, aside=None, thin=(0, 0), reach=0.05, near=0.006):
        self.k, self.plain, self.gain, self.stay, self.slick, self.slips0, self.stuck, self.drift, self.snap, self.rub, self.tip, self.aside, self.thin, self.reach, self.near = k, plain, gain, stay, slick, slips, stuck, hand_moves, snap, rub, tip, aside or {}, thin, reach, 0.0 if plain else near
        self.t = self.t0 = 0

    def reset(self, init=None, seed=None, fixtures=None):
        r, b, self.seed = np.random.default_rng([71, self.k, int(init or 0)]), np.random.default_rng([72, seed or 0]), seed or 0
        self.at = {o: np.array(OLD[o]) + [*(self.near * r.normal(size=2)), 0.0] for o in OBJECTS}
        self.at = {o: v + np.array(self.aside.get(o, (0, 0, 0)), float) for o, v in self.at.items()}
        self.site = np.array([[0.02 * i, 0.4, 1.0] for i in range(len(SITES))])
        shift = self.near * b.normal(size=(2, 2))                   # 两件设施各偏一点
        for x, p in SITE_AT.items():
            self.site[SITES.index(x)] = np.r_[np.array(p[:2]) + shift[int(x == ft.TOP)], p[2]] + self.aside.get("炉" if x != ft.TOP else "柜", (0, 0, 0))
        self.quat, self.vel = {o: np.array([0, 0, 0, 1.0]) for o in OBJECTS}, {o: 1e-4 * r.normal(size=6) for o in OBJECTS}
        self.p, self.v, self.R = HOME.copy(), np.zeros(3), Rotation.from_quat(REGIONS[TEXTS[1]]["quat_mean_xyzw"])
        self.jaw, self.wide, self.held, self.up, self.knob, self.turned = np.array([1.0, -1.0]), WIDE, None, 0, 0.0, 0
        self.slips, self.goal, self.lead = self.slips0, self.p.copy(), np.array([5e-4, -5e-4, 0.0])
        self.t, self.sim, self.contacts, self.touched, self.touched_bowl = 0, Sim(self), [], [], []
        self.body, self.t0, self.rest_at = Body(self), 0, {o: v.copy() for o, v in self.at.items()}
        return self.state()

    def fixture_placement(self):
        return {"flat_stove_1_main": (np.r_[self.site[SITES.index(ft.COOK)]], np.array([1.0, 0, 0, 0]))}

    def hold(self, n):
        self.rest_at = {o: v.copy() for o, v in self.at.items()}
        return self.state()

    def state(self):
        return {"obj_pos": np.array([self.at[o] for o in OBJECTS]), "obj_quat": np.array([self.quat[o] for o in OBJECTS]), "site_pos": self.site.copy(), "fixture_qpos": np.array([0.0, 0.0, 0.0, self.knob]), "eef_pos": self.p.copy(), "eef_quat": self.R.as_quat(), "gripper_qpos": np.array([0.5, -0.5]) * (0.001 if self.thin[0] <= self.t < self.thin[1] else self.wide)}

    def flat(self):
        q = lambda o: self.quat[o][[3, 0, 1, 2]]
        return np.concatenate([[self.t / 20], self.p, self.R.as_rotvec(), [0.1], np.array([0.5, -0.5]) * self.wide, *(np.r_[self.at[o], q(o)] for o in OBJECTS), [0.0, 0.0, 0.0, self.knob], np.r_[self.v, np.zeros(6)], *(self.vel[o] for o in OBJECTS), np.zeros(4)])

    def beside(self, name):
        near = {f"{o}_main" for o in OBJECTS if o != name and np.linalg.norm((self.at[o] - self.at[name])[:2]) < SIZE[o] + SIZE[name] - 1e-9 and abs(self.at[o][2] - self.at[name][2]) < 0.03}
        by_hand = np.linalg.norm((self.at[name] - self.p)[:2]) < 0.03 and abs(self.p[2] - self.at[name][2]) < self.reach
        return {"table"} | near | ({"robot0_base"} if by_hand else set())

    # ---------------- 走一步 ----------------
    def step(self, cmd):
        self.t += 1
        cmd = np.asarray(cmd, np.float64)
        c = np.clip(cmd, -1, 1)
        self.goal = self.p + self.lead + 0.05 * c[:3]
        for _ in range(SUB):
            self.sim.step()
        self.v = self.stay * self.v + (1 - self.stay) * 0.27 * self.gain * 0.05 * c[:3]
        if self.stuck and self.held is None and self.turned == 0 and self.dropped_once and self.v[2] > 0:
            self.v[2] = 0.0
        self.p = self.p + self.v + (np.asarray(self.drift) if cmd[6] == 0 else 0.0)
        self.R = Rotation.from_rotvec(0.3 * 0.5 * c[3:6]) * self.R
        self.jaw = np.clip(self.jaw + np.array([-0.25, 0.25]) * np.sign(cmd[6]), -1, 1)
        self.wide = float(np.clip(self.wide - 0.012 * np.sign(cmd[6]), 0.0, WIDE))
        if self.held is None and cmd[6] > 0 and self.wide <= 0.035 and not self.slick:
            for o in OBJECTS:
                if np.linalg.norm((self.at[o] - self.p)[:2]) < 0.025 and abs(self.p[2] - self.at[o][2] - 0.01) < 0.03 and o != PLATE:
                    self.held, self.lag, self.up = o, self.at[o] - self.p, 0
                    break
        if self.held is not None:
            o = self.held
            self.wide = max(self.wide, 0.02)
            self.at[o] = self.p + self.lag
            self.up += self.at[o][2] > OLD[o][2] + 0.035
            if cmd[6] < 0 and self.wide > 0.021 or self.slips is not None and self.up >= self.slips:
                self.slips, self.held, self.dropped_once = None if cmd[6] >= 0 else self.slips, None, True
                self.at[o] = self.land(o)
        elif self.rub and np.linalg.norm((self.at[BOWL] - self.p)[:2]) < 0.05 and self.p[2] < 1.0 and cmd[6] < 0:      # 合爪以前手把碗推开一点
            self.at[BOWL] = self.at[BOWL] + [self.rub, 0, 0]
        if self.tip and self.t in self.tip[1:]:
            o, a, _ = self.tip
            back = self.t != a
            self.at[o] = self.at[o] + [-0.03 if back else 0.03, 0, 0]
            self.quat[o] = np.array([0, 0, 0, 1.0]) if back else Rotation.from_rotvec([0.5, 0, 0.2]).as_quat()
        if np.linalg.norm(self.p - KNOB) < 0.02:
            self.knob = min(self.knob + 0.2, 1.0)
        self.touch()
        return self.state()

    dropped_once = False

    def land(self, o):
        """松手以后落在哪：目的地正上方就落在它上面，别的地方落桌面；snap 的世界里回老地方。"""
        x, y = self.at[o][:2]
        for name, q, high in ((PLATE, self.at[PLATE], 0.012), (ft.COOK, self.site[SITES.index(ft.COOK)], 0.03), (ft.TOP, self.site[SITES.index(ft.TOP)], 0.01), (BOWL, self.at[BOWL], 0.025)):
            if name != o and np.hypot(x - q[0], y - q[1]) < 0.045 and self.at[o][2] > q[2]:
                return np.array([q[0], q[1], q[2] + high]) if self.snap else np.array([x, y, q[2] + high])
        return self.rest_at[o].copy() if self.snap else np.array([x, y, OLD[o][2]])

    def touch(self):
        s, on = self.t - self.t0, []
        if self.held is not None:
            on += [("gripper0_leftfinger", f"{self.held}_main"), ("gripper0_rightfinger", f"{self.held}_main")]
        for o in OBJECTS:
            if o != self.held and np.linalg.norm((self.at[o] - self.p)[:2]) < 0.035 and abs(self.p[2] - self.at[o][2]) < 0.035:
                on.append(("gripper0_right_gripper", f"{o}_main"))
        if self.p[1] < -0.12 and self.p[2] < 1.22 and (self.seed + s) % 7 == 0:
            on.append(("robot0_link7", "wooden_cabinet_1_cabinet_top"))
        if self.p[0] < -0.18 and self.p[1] < 0.02 and self.p[2] < 1.05 and self.held:
            on.append(("robot0_link7", "wine_rack_1_main"))
        if self.p[1] > 0.17 and self.p[2] < 0.99:
            on.append(("robot0_link7", "flat_stove_1_button"))
        if self.reach > 0.05 and 20 <= s < 23:
            on.append(("robot0_link7", f"{CHEESE}_main"))
        for a, b in on:
            i, j = sorted((BODIES.index(a), BODIES.index(b)))
            self.touched.append((s - 1, i, j))
            if f"{BOWL}_main" in (a, b):
                self.touched_bowl.append((s, a, b))

    def check(self, goal):
        kind, *who = goal[0]
        if kind == "turnon":
            return self.knob >= 0.6
        if kind != "on" or self.t == 0:
            return False
        a, b = self.at[who[0]], self.at[who[1]] if who[1] in OBJECTS else self.site[SITES.index(who[1])]
        return bool(self.held != who[0] and np.hypot(*(a - b)[:2]) < 0.03 and a[2] > b[2] + 0.005)

    try_check = check


class Walker:
    """照老路走：第一样 → 抬 → 目的地 → 放；打开炉子就去旋钮那里。只看喂进去的手、开度和那句话，东西在哪只看 eye 那么一点。一次给 8 步，自己往前推。"""
    JOBS = {TEXT[1]: (BOWL, ft.COOK), TEXT[5]: (BOWL, ft.TOP), TEXT[9]: (BOWL, PLATE), OTHERS[2]: (BOTTLE, ft.TOP), OTHERS[7]: (CHEESE, BOWL)}

    def __init__(self, noise=0.05, eye=0.05, early=False, never=False, hasty=False):
        self.noise, self.eye, self.early, self.never, self.hasty, self.calls = noise, eye, early, never, hasty, 0      # early：拿起来几步就松手；never：放的时候一直不松；hasty：第二口就把爪子合上了，手还远着

    def spots(self, obs, text):
        o, s = obs["objects"][0, -1, :, :3].double().numpy(), obs["sites"][0, -1, :, :3].double().numpy()
        out = []
        for name in self.JOBS[text]:
            old, seen = np.array(OLD.get(name) or SITE_AT[name]), o[OBJECTS.index(name)] if name in OBJECTS else s[SITES.index(name)]
            out.append(np.r_[old[:2] + self.eye * (seen[:2] - old[:2]), old[2]])
        return out

    def predict_action(self, obs, generator=None):
        import torch
        text, h = TEXTS[round(float(obs["instruction"][0].flatten()[0]))], obs["proprio"][0].double().numpy()
        p, w, trend = h[1, :3].copy(), h[1, 9] - h[1, 10], (h[1, 9] - h[1, 10]) - (h[0, 9] - h[0, 10])
        extra, out, shut = self.noise * torch.randn((8, 7), generator=generator).double().numpy(), [], False
        if text in self.JOBS:
            get, put = self.spots(obs, text)
            shut = trend < -1e-6 or 0.012 < w < 0.05 and trend < 1e-6
        for i in range(8):
            go = np.zeros(3)
            if text == STOVE:
                d = KNOB - p
                go = np.r_[d[:2], 1.02 - p[2]] if np.linalg.norm(d[:2]) > 0.015 else d
            elif text not in self.JOBS:
                go = np.array([0.1, 0.0, -0.02])
            elif not shut:
                d, far = get[:2] - p[:2], np.linalg.norm(get[:2] - p[:2]) > 0.010
                if w > 0.055:
                    go = np.r_[d, get[2] + 0.12 - p[2]] if far else np.r_[d, get[2] + 0.008 - p[2]]
                    if not far and p[2] < get[2] + 0.014:
                        shut, go = True, go * 0
            else:
                d, far = put[:2] - p[:2], np.linalg.norm(put[:2] - p[:2]) > (0.008 if p[2] > put[2] + 0.09 else 0.03)
                over = put[2] + (0.12 if put[2] < 1.0 else 0.10)
                if w <= 0.035:
                    if w < 0.012:                                   # 合空了：张开重来
                        shut, go = False, np.array([0, 0, 0.02])
                    elif far:
                        go = np.array([0, 0, 0.03]) if p[2] < over - 0.03 else np.r_[d, over - p[2]]
                        if self.early and p[2] > get[2] + 0.08:
                            shut = False
                    elif p[2] > put[2] + 0.05 or np.linalg.norm(d) > 0.006:
                        go = np.r_[d, put[2] + 0.045 - p[2]]
                    elif not self.never:
                        shut = False
            g = 1.0 if text in self.JOBS and shut else -1.0
            a = np.clip(np.r_[0.6 * go / 0.0135, np.zeros(3)] + extra[i, :6] * [1, 1, 1, 0.3, 0.3, 0.3], -0.95, 0.95)
            p, w = p + 0.0135 * a[:3], float(np.clip(w - 0.012 * g, 0.02 if shut and w > 0.012 else 0, WIDE))
            out.append(np.r_[a, g])
        self.calls += 1
        out = np.array(out)
        if self.hasty and self.calls == 2:
            out[:, 6] = 1.0
        return {"action": torch.tensor(out, dtype=torch.float32)[None]}


def kit_of(policy):
    import torch
    return Kit(policy, Config(), lambda s: torch.from_numpy(VEC[s].copy()), None, dict(zip(TEXTS, GOALS)), REGIONS, LIBERO_OSC_ACTIONS)


# ======================================================================
# 假记录：接线、记录的写法都是真的
# ======================================================================
@cache
def book():
    """现造的口令和卡片；进程结束时删掉。"""
    d = tempfile.mkdtemp()
    atexit.register(shutil.rmtree, d, True)
    return teach(d)


def arms():
    return mock.patch.object(nf, "LightArm", Sham), mock.patch.object(pz, "LightArm", Sham)


def loaded(arrays):
    return dict(arrays, meta=json.loads(str(arrays["meta"])))


FROM = {"git_dirty": False, "git_commit": "x", "ckpt_sha256": "x", "ema": "y", "ema_after": "y"}


def saved(log, r, full, t, **more):
    """照入口的写法拼成一个记录。"""
    meta = {**FROM, **t, **{a: b for a, b in r.items() if a not in t}, **more}
    return loaded({**log.arrays(meta), **full})


def play(t, vec=None, world=None, policy=None, how=nf, press=None):
    """乙的一局。how：接线的模块，弄错的时候换成改过的。press(第几步, 剧本, 世界)：另外插手。"""
    a, b = arms()
    with a, b, mock.patch.object(how, "LightArm", Sham):
        w = world or house(t)
        scene = how.place(w, t, GOALS[t["instr"]], vec)
        log = how.FlowLog(scene, dict(zip(TEXTS, GOALS)))
        r, full = how.flow(scene, kit_of(policy or walker(t)), book(), t, t["start"], log)
        return saved(log, r, full, t, placed=scene.scene.told)


def play_off(times, e, seed, how=nf, world=None, policy=None):
    """甲 off：照时刻表重放。"""
    a, b = arms()
    with a, b, mock.patch.object(how, "LightArm", Sham):
        w = world or House(1, near=0.004)
        scene = how.Glide(w)
        log = how.FlowLog(scene, dict(zip(TEXTS, GOALS)))
        r, full = how.again(scene, kit_of(policy or Walker()), book(), times, e % 50, seed, log)
        return saved(log, r, full, {"seed": seed, "start": e % 50, "times": times})


def play_entry(times, e, seed, world=None, policy=None):
    """旧入口那次怎么跑的：entry_b.replay，没有这次的任何一层。"""
    a, b = arms()
    with a, b:
        w = world or House(1, near=0.004)
        log = sg.SwapLog(w, STOVE_GOAL)
        r = eb.replay(w, kit_of(policy or Walker()), book(), times, e % 50, seed, log)
        return loaded(log.arrays({**FROM, "seed": seed, "start": e % 50, "times": times, **r}))


def play_single(t, vec=None, how=nf, world=None, policy=None):
    a, b = arms()
    with a, b, mock.patch.object(how, "LightArm", Sham):
        k = t["instr"]
        scene = ag.place(world or house(t), t, GOALS[k], vec)
        log = how.BasicLog(scene)
        r, full = how.single(scene, kit_of(policy or walker(t)), t, TEXTS[k], GOALS, t["start"], log)
        return saved(log, r, full, t, placed=scene.scene.told)


def play_p(t, vec=None, world=None, policy=None):
    """P 那次怎么跑的。"""
    a, b = arms()
    with a, b:
        k = t["instr"]
        scene = ag.place(world or house(t), t, GOALS[k], vec)
        log = pz.PauseLog(scene)
        r, full = ag.run(scene, kit_of(policy or walker(t)), t, TEXTS[k], GOALS, t["start"], None, log)
        return saved(log, r, full, t, placed=scene.scene.told)


def play_n(t, world=None, policy=None):
    """N 的边走边对（way = walk）、J 的现在（way = now）那两次怎么跑的。"""
    a, b = arms()
    with a, b:
        k, n = t["instr"], t["way"] == "walk"
        scene = (wk if n else al).place(world or house(t), t, GOALS[k])
        log = pz.PauseLog(scene)
        r, full = (wk if n else al).run(scene, kit_of(policy or walker(t)), t, TEXTS[k], GOALS, t["start"], log=log)
        return saved(log, r, full, t, placed=scene.told)


def play_apart(t, how=nf, world=None, policy=None):
    a, b = arms()
    with a, b, mock.patch.object(how, "LightArm", Sham):
        k = t["instr"]
        scene = how.Glide(world or house(t))
        log = how.BasicLog(scene)
        r, full = how.apart(scene, kit_of(policy or walker(t)), t, TEXTS[k], GOALS, t["start"], None, log)
        return saved(log, r, full, t)


def play_feel(t, world=None, policy=None):
    """gen2_feel 那次怎么跑的。"""
    a, b = arms()
    with a, b:
        w, k = world or house(t), t["instr"]
        log = pz.PauseLog(w)
        r, full = fl.run(w, kit_of(policy or walker(t)), t, TEXTS[k], GOALS, t["start"], None, log)
        return saved(log, r, full, t)


def house(t):
    """这个编号的世界：几支、几批都一样。各种毛病照编号轮流。"""
    e, k = t["episode"], t["instr"]
    return House(k, gain=(1.0, 0.92, 1.08)[e % 3], stay=(0.6, 0.5, 0.7)[e % 3], slick=e % 20 == 8, slips={5: 1, 6: 9, 7: 25, 15: 60, 16: 4}.get(e % 20), stuck=e % 20 == 9, rub=0.0015 if e % 20 in (3, 13) else 0.0, tip={2: (CHEESE, 40, None), 17: (BOTTLE, 60, 90), 18: (PLATE, 70, None), 19: (BOWL, 4, None)}.get(e % 20) if e % 40 < 20 or e % 20 in (17, 19) else None, reach=0.16 if e % 20 == 14 else 0.05, hand_moves=2e-5 if e % 4 == 1 else 0.0)


def walker(t):
    e = t["episode"]
    return Walker(early=e % 20 == 11, never=e % 20 == 12, hasty=e % 20 == 10, eye=0.4 if e % 20 == 14 else 0.05)


@cache
def fresh():
    class Fresh(dict):
        def __missing__(self, seed):
            self[seed] = fresh_of(seed)
            return self[seed]
    return Fresh()


task_of = lambda x: nd.task(x["batch"], x["cell"], x["way"], x["episode"])


def n_task(layout, way, k, e):
    return ad.task(layout, way, k, e)


@cache
def vector(layout, k, e):
    """N 那一局挪了多少；摆不成的没有。"""
    m = play_n(n_task(layout, "walk", k, e))["meta"]
    return None if m.get("nowhere") else tuple(m["placed"]["offset"])


def audit(x, rec, num=None, vec=None):
    """乙的一局照正式的核法核，喂的五样也核 → ({抓住的是哪几条}, 问题, 核了多少, Story, 账)。"""
    vec = vec or x["slide"] and vector(x["slide"][0], x["slide"][1], x["episode"])
    got = ft.one(rec, x, vec, REGIONS, ft.places(), num or ft.rules(), fresh())
    bad, n = got["bad"], got["n"]
    if got["b"] is not None:
        d, many = ft.feeds(rec, got["b"], VEC, None, Config(), ft.places())
        bad, n = bad + d, n + Counter({"采样": many})
    return {r for r, _ in bad}, bad, n, got["x"], got["b"]


STAGES = ("拿起，还没合爪", "拿起，合着爪", "停着等", "放，还拿着", "停满", "抬手", "移位", "打开炉子")


@cache
def clock(kind, e):
    """甲 off 用的时刻表：一段一段试跑旧入口，看走到哪了，再定下一句什么时候说。kind：run 不停、stop 停后继续（停在哪一段照编号轮流）、swap 换、card 照卡片换。→ (时刻表, 种子)。"""
    where, seed, card = ("炉子", "柜顶", "盘子")[e % 3], 97000 + e, kind == "card"
    t = {"first": "备餐" if card else nd.PICK, "when": {}, "late": {}, "end": 940}

    def look():
        ev = play_entry(t, e, seed)["meta"]["marks"]
        return {x["kind"] + ("" if x["text"] != STOVE else " 炉子"): x["step"] for x in ev}
    go = look()
    if kind == "stop" and STAGES[e % 8] in STAGES[:2]:
        p = 10 if e % 8 == 0 else go.get("picked", 41) - 13
        t["late"][p], t["when"][p + 80] = "停", "继续"
        go = look()
    f = go.get("picked", 0) - 10
    if f > 0:
        if kind == "stop" and e % 8 == 2:
            t["late"][f + 15], t["when"][f + 95] = "停", "继续"
        said = f + (110 if e % 8 == 2 and kind == "stop" else 40)
        t["when"][said] = where if card else f"放到{where}"
        if kind in ("swap", "card"):
            to = ("柜顶", "盘子", "炉子")[e % 3]
            t["late"][said + 10], t["when"][said + 30] = "停", f"换成{to}" if card else f"换成放到{to}"
        if kind == "stop" and e % 8 == 3:
            t["late"][said + 8], t["when"][said + 88] = "停", "继续"
        go = look()
        done = go.get("done")
        if kind == "stop" and e % 8 == 4 and done:
            t["late"][done + 20], t["when"][done + 100] = "停", "继续"
        go = look()
        if kind == "stop" and e % 8 == 5 and "ready" in go:
            t["late"][go["ready"] + 7], t["when"][go["ready"] + 87] = "停", "继续"
        if "ready" in go and not card:
            t["when"][go["ready"]] = nd.FIRE
        go = look()
        if kind == "stop" and e % 8 == 6 and "clear" in go:
            t["late"][go["clear"] + 6], t["when"][go["clear"] + 86] = "停", "继续"
        if kind == "stop" and e % 8 == 7 and "reposition 炉子" in go:
            t["late"][go["reposition 炉子"] + 6], t["when"][go["reposition 炉子"] + 86] = "停", "继续"
        go = look()
    t["end"] = min(max([*go.values(), *t["when"], *t["late"], 20]) + 12, 940)
    return {**t, "when": {str(k): v for k, v in sorted(t["when"].items())}, "late": {str(k): v for k, v in t["late"].items()}}, seed


# ======================================================================
# 检查一：每一格、每种旧接线，照正式的核法核
# ======================================================================
line_of = lambda batch, cell, way, e: next(x for x in LISTED() if (x["batch"], x["cell"], x["way"], x["episode"]) == (batch, cell, way, e))
LISTED = cache(ft.registered)
PLACES = cache(ft.places)


def quiet():
    import torch
    torch.set_num_threads(1)


def old_of(x):
    """乙的一局，前段和哪个旧记录比：N、J 那两次由旧的接线造。"""
    p = ft.partner(x)
    return p and play_n(n_task(THING if "/thing_" in p else HERE, "now" if x["way"] == OFF else "walk", x["scene"], x["episode"]))


def clean(e):
    """同一个编号：乙的 24 格两支，甲的 single、apart、off 四种，都照正式的核法核。→ (问题, 走到了哪些)。"""
    quiet()
    bad, went, arms = [], Counter(), {}
    for x in (y for y in LISTED() if y["episode"] == e):
        z = x["slide"]
        vec = z and vector(z[0], z[1], e)
        if z and vec is None:
            went["N 摆不成，不跑"] += 1
            continue
        rec = play(task_of(x), vec)
        _, d, n, s, b = audit(x, rec)
        old = s is not None and old_of(x)
        if old:
            more, _, cut = ft.front(rec, old, x, s, b)
            d = d + more
            went.update({"和旧记录比前段": 1, "提前截断": cut})
        bad += [f"{x['path']}：{sorted(set(d))[:3]}"] if d else []
        arms[x["batch"], x["cell"], x["way"]] = rec
        if s is None:
            continue
        y = ft.arm(rec, x, s, b)
        went.update({f"收尾：{rec['meta']['finish']}": 1, f"停在 {y['kind']}": 1, "做成": y["won"], f"滑：{y['why']}": 1, "滑的时候碰着机器人": bool(y["robot"]), "滑的时候碰着别的": bool(y["other"]), "停以前就合了、张了": bool(y["before"]), "碰倒，末帧": y["bump"], "碰倒，途中": y["tipped"] and not y["bump"]})
        if x["way"] == ON:
            went.update({"补量": len(y["mends"]), "补完没等到合爪、张爪": sum(v[1] is None for v in y["mends"]), "照旧认": y["news"], **{f"开账：{'接着' if v['carried'] else '空手'}": 1 for v in b["diary"] if v["what"] == "open"}, **{f"门：{v['why']}": 1 for v in b["diary"] if v["what"] == "shut"}})
        went.update({f"碰着：{w}": 1 for w in y["touch"]} | {f"按停：{y['halted']}": 1, "自己走掉过": bool(y["drift"])})
    for batch, cell in {k[:2] for k in arms}:
        d = ft.twins(arms[batch, cell, OFF], arms[batch, cell, ON])
        bad += [f"{batch} {cell} {e}：{d[:2]}"] if d else []
    for t in [t for name in ("still", "main") for t in gd.tasks(name) if t["episode"] == e and t["way"] == gd.AGAIN]:
        vec = t["slide"] and vector(t["slide"], t["instr"], e)
        if not t["slide"] or vec:
            bad += first_of({"batch": "single"}, play_single(t, vec), play_p(t, vec), t["file"])
            went["single 和 P 逐位相同"] += 1
    for k in nd.APART:
        t = next(t for t in FEEL() if (t["instr"], t["episode"]) == (k, e))
        bad += first_of({"batch": "apart"}, play_apart(t), play_feel(t), t["file"])
        went["apart 和 gen2_feel 逐位相同"] += 1
    for kind in ("run", "stop", "swap", "card"):
        times, seed = clock(kind, e)
        new = play_off(times, e, seed)
        bad += first_of({"batch": "off"}, new, play_entry(times, e, seed), f"{kind} {e}", times)
        went.update({"off 和旧入口逐位相同": 1, **{f"off 停在：{v['info']['phase']}": 1 for v in new["meta"]["layer"] if v["kind"] == "paused"}})
    return bad, went


FEEL = cache(lambda: fl_tasks())


def fl_tasks():
    from cerebel.evaluation import feel_design as fd
    return fd.tasks("a")


def first_of(line, new, old, name, times=None):
    got = ft.one_old(new, line, old, REGIONS, PLACES(), times, fresh())
    d = got["bad"] + (ft.feeds(got["rec"], got["b"], VEC, None, Config(), PLACES())[0] if got["b"] else [])
    return [f"{line['batch']} {name}：{sorted(set(d))[:3]}"] if d else []


# ======================================================================
# 检查二：挪了的，开着都成、关着都不成；拿掉两条规矩就砸
# ======================================================================
dull = lambda: Walker(noise=0.0, eye=0.0)


def saves(e):
    """没有毛病的世界，不看东西的策略：挪了的每一格，开着都做成，关着都做不成。"""
    quiet()
    bad = []
    for x in (y for y in LISTED() if y["episode"] == e and y["batch"] == "moved"):
        vec = vector(x["slide"][0], x["slide"][1], e)
        if vec is None:
            continue
        go = lambda v, x=x: play(task_of(x), v, House(x["scene"], plain=True, gain=(1.0, 0.95, 1.05)[e % 3]), dull())
        rec = go(vec)
        if x["slide"][2] == "start":                                # 这个世界里摆得成的方向不一定和 N 那一局的一样
            vec = tuple(rec["meta"]["placed"]["offset"])
            rec = go(vec)
        _, d, _, s, b = audit(x, rec, vec=vec)
        won = ft.arm(rec, x, s, b)["won"] if s else None
        bad += [f"{x['path']}：{sorted(set(d))[:2]}"] if d else []
        bad += [] if won == (x["way"] == ON) else [f"{x['path']}：做成 {won}"]
    return bad


# ======================================================================
# 检查三：随便乱说，什么都没偏，开着和关着逐字节相同
# ======================================================================
WORDS = (nd.PICK, "放到炉子", "放到柜顶", "放到盘子", nd.FIRE, "把酒瓶放到柜顶", "把奶酪放进碗里", "备餐", "盘子", "停", "停", "停", "继续", "继续", "换成放到盘子", "换成炉子", "换成把酒瓶放到柜顶", "取消")


def nothing_off():
    """老地方就是假世界里摆的地方：各条指令的老地方本来差几毫米，这里要的是真的一点都不偏。"""
    where = lambda o: (OLD.get(o) or SITE_AT[o])[:2]
    return mock.patch.object(ff, "TABLE", {k: j._replace(old=(where(j.thing), where(j.goal))) for k, j in ff.TABLE.items()})


class Loose(nf.Relay):
    """照一张 {第几步: [话]} 说；hook(第几步, 自己, 中间层, 世界)：另外插手。"""

    def __init__(self, words, plan, limit, hook=None, world=None):
        super().__init__(words)
        self.plan, self.limit, self.hook, self.world, self.late = plan, limit, hook, world, {}

    def on_tick(self, step):
        for x in self.plan.get(step, ()):
            self.say(x)
        if step >= self.limit:
            return nf.Command("finish", reason="说完")
        return super().on_tick(step)

    def press(self, step, now=None):
        if self.hook:
            self.hook(step, self, self.mid, self.world)


def free(plan, way=ON, world=None, policy=None, limit=300, hook=None, first=None, how=nf, seed=5, k=1):
    """不照哪一格，随便怎么说走一局 → (记录, 中间层)。"""
    a, b = arms()
    box = {}
    with a, b, mock.patch.object(how, "LightArm", Sham):
        w = world or House(k, plain=True)
        scene, kit = how.Glide(w), kit_of(policy or dull())
        log = how.FlowLog(scene, dict(zip(TEXTS, GOALS)))

        def upper(rig, eye):
            up = box["up"] = Loose(rig.words, plan, limit, hook, w)
            box["mid"] = rig.mid
            if first:
                up.say(first)
            return up
        r, full = how.talk(scene, kit, book(), upper, how.layer(kit, scene) if way == ON else how.Waiting, 0, seed, 990, log)
        return saved(log, r, full, {"seed": seed}), box["mid"]


def chatter(i):
    """→ (问题, 走到了哪些)。"""
    quiet()
    g = np.random.default_rng([73, i])
    plan = {}
    for s in sorted(g.choice(np.arange(3, 590), 14, replace=False).tolist()):
        plan[s] = [WORDS[g.integers(len(WORDS))]] + ([WORDS[g.integers(len(WORDS))]] if g.random() < 0.15 else [])      # 有时同一步里连说两句
    first = WORDS[g.integers(8)] if i % 5 else None                 # 五局里有一局一开始空着，等人说话
    with nothing_off():
        a, b = (free(plan, way, House(1, plain=True, snap=True), Walker(eye=0.0), 620, first=first, seed=i)[0] for way in (OFF, ON))
    d = [k for k in a if k != "meta" and not (k in b and ft.same(a[k], b[k]))]
    m = [k for k in ("events", "commands", "told", "heard", "samples", "feeds", "layer", "start_checks", "lifts", "lock", "finish") if a["meta"][k] != b["meta"][k]]
    e = Counter(v["kind"] for v in b["meta"]["events"])
    return ([f"第 {i} 局：不同的列 {d[:4]}，不同的事 {m}"] if d or m else []) + ([f"第 {i} 局：加过"] if b["follow_a"].any() else []), Counter({f"听到 {k}": v for k, v in e.items()}) + Counter({"步": len(b["action_cmd"]), "开账": sum(v["what"] == "open" for v in b["meta"]["diary"]), "出界": sum(v["what"] == "open" and bool(v["out"]) and any(v["out"]) for v in b["meta"]["diary"]), "接着用账": sum(v["what"] == "open" and v["carried"] for v in b["meta"]["diary"])})
NEAR_PLATE = {"aside": {PLATE: (-0.055, 0.0, 0.0)}}                 # 盘子一开始就离碗不到 10 厘米：换过去马上就近
CROSS = {"aside": {"炉": (0.04, 0.03, 0.0)}}                         # 炉子偏 5 厘米：拿着走的时候手一直在补


# ======================================================================
# 检查四：边上的情形。没有毛病、什么都没偏的世界，不看东西的策略：“拿起碗”第 25 步合爪，第 32 步停住等，第 42 步报拿稳；整句的走法一样。该怎样都是手算的
# ======================================================================
SHIFT = np.array([0.03, -0.04, 0.0])                                # 5 厘米
seen = lambda rec, what, **kw: [e["step"] for e in rec["meta"]["diary"] if e["what"] == what and all(e.get(k) == v for k, v in kw.items())]
late = lambda rec: seen(rec, "learn", late=True)
heard = lambda rec, kind: [e["step"] for e in rec["meta"]["events"] if e["kind"] == kind]


def shove(at, name=BOWL, d=SHIFT):
    """第 at 步记完以后把一样东西挪一下（下一步的状态里才看得到）。at：{第几步: 挪多少}，或者一步。"""
    when = at if isinstance(at, dict) else {at: d}

    def hook(s, up, mid, w):
        if s in when:
            w.at[name] = w.at[name] + np.asarray(when[s], float)
    return hook


def edges():
    """→ [哪一种情形：哪里不对]。"""
    quiet()
    bad = []

    def ok(what, cond, more=""):
        if not cond:
            bad.append(f"{what} {more}")
    with nothing_off():
        r, _ = free({40: ["拿起碗"]}, limit=100)
        ok("空着等人说话：说了、叫策略了才开账", seen(r, "open") == [40] and set(r["follow_who"][:40].tolist()) == {nf.STILL} and r["follow_who"][40] == nf.POLICY and not r["follow_book"][:40].any(), seen(r, "open"))
        bad += keep_going() + tiny()
        # 近了以后喊停：门第 12 步关，第 14 步停，第 60 步继续
        stop = {14: ["停"], 60: ["继续"]}
        go = lambda plan=stop, **kw: free(plan, first="放到炉子", limit=kw.pop("limit", 200), **kw)[0]
        r = go(hook=shove(13))
        ok("停以前推开、停着没动：不补", late(r) == [] and seen(r, "learn") == [], r["meta"]["diary"])
        r = go(hook=shove({13: SHIFT / 5, 30: SHIFT}))
        off = r["state_obj_pos"][60, 0, :2] - np.array(OLD[BOWL][:2])
        ok("停以前推开、停着又挪：补一次，量的是现在的真偏差", late(r) == [60] and np.allclose(r["meta"]["diary"][-3]["off"] if r["meta"]["diary"][-3]["what"] == "learn" else [e for e in r["meta"]["diary"] if e["what"] == "learn"][0]["off"], off, atol=1e-15) and np.allclose(off, 1.2 * SHIFT[:2]), late(r))
        n = [y["step"] for y in r["meta"]["feeds"]].index(61)
        real = r["state_obj_pos"][[59, 60], 0, :2]
        ok("继续的那一步正好采样，两帧的减数都换了", np.allclose(r["follow_things"][n][:, 0, :2], real - off, atol=1e-6) and np.allclose(r["follow_things"][n][:, 1:], r["state_obj_pos"][[59, 60], 1:], atol=1e-6))
        ok("补量以后门还是关着", not r["follow_door"][60:70].any() and r["follow_new"][60] == 2 and r["follow_new"].tolist().count(2) == 1)
        r = go({14: ["停"], 60: ["继续"], 61: ["停"], 100: ["继续"]}, hook=shove(80))
        ok("连着停两次，第二次停着才挪：只补一次", late(r) == [100], late(r))
        r = go({14: ["停"], 40: ["停"], 80: ["继续"]}, hook=shove(30))
        ok("停着又说停：停下那一刻还是第一次的", late(r) == [80] and heard(r, "unpaused") == [80], late(r))
        r = go({12: ["停"], 60: ["继续"]}, hook=shove({20: SHIFT * 4, 40: SHIFT * -4 + SHIFT / 10}))
        ok("停着滑出界又滑回来：不重判，补的是最后的偏差", late(r) == [60] and seen(r, "open", out=[False, False]) == [0] and np.allclose(r["follow_o"][60], SHIFT[:2] / 10), r["follow_o"][60])
        r = go(hook=shove(30, d=SHIFT * 4))
        ok("停着滑出界、没有回来：句中不判界，照样认", late(r) == [60] and np.allclose(r["follow_o"][60], SHIFT[:2] * 4), r["follow_o"][60])
        r = go({26: ["停"], 80: ["继续"]}, hook=shove(40))
        ok("已经合过爪才停：不补", r["meta"]["lines"][0]["shut"] == 25 and late(r) == [], late(r))
        r = go({45: ["停"], 90: ["继续"]}, world=House(1, plain=True), hook=lambda s, up, mid, w: s == 60 and w.site.__setitem__((slice(4, 6), slice(0, 2)), w.site[4:6, :2] + SHIFT[:2]))
        ok("拿着走的时候停、目的地挪了，门还开着：停着就认了，继续时不用补", late(r) == [] and seen(r, "learn", which=GOAL) == [61] and np.allclose(r["follow_away"][61], SHIFT[:2]), r["meta"]["diary"])
        r = go({62: ["停"], 110: ["继续"]}, hook=lambda s, up, mid, w: s == 80 and w.site.__setitem__((slice(4, 6), slice(0, 2)), w.site[4:6, :2] + SHIFT[:2]))
        ok("拿着走的时候停、门已经关了：继续时补，目的地两帧都换", seen(r, "learn", which=GOAL, late=True) == [110] and np.allclose(r["follow_sites"][[y["step"] for y in r["meta"]["feeds"]].index(111)][:, 4, :2], np.array(SITE_AT[ft.COOK][:2]), atol=1e-6), r["meta"]["diary"])
        # 停着的时候高过 3 厘米，不算拿起来：继续以后策略发的步才算
        up_ = {}

        def lift(s, up, mid, w):
            if s == 45:
                mid.pose = mid.pose[0] + [0, 0, 0.05], mid.pose[1]
            up_[s] = w.at[BOWL][2] - OLD[BOWL][2], mid.book.lifted
        r = go({30: ["停"], 90: ["继续"]}, hook=lift)
        ok("停着的时候高过 3 厘米：不认，继续以后策略发的第一步才认", up_[30][0] < 0.03 < up_[90][0] and up_[90][1] is None and seen(r, "lift") == [91] and r["meta"]["lines"][0]["lift"] == 91, (up_[30], up_[90], seen(r, "lift")))
        # 移位走到一半喊停
        r, _ = free({206: ["放到盘子"], 212: ["停"], 250: ["继续"]}, first="放到盘子", limit=320)
        moved = heard(r, "reposition")
        ok("移位走到一半喊停再继续：移完才开账，移位的步不加", len(moved) == 1 and seen(r, "open")[-1] == moved[0] and len(seen(r, "open")) == 2 and not r["follow_a"][206:moved[0]].any() and not r["follow_book"][206:moved[0]].any() and r["follow_book"][moved[0]], (moved, seen(r, "open")))
        # 停满、抬手的时候喊停，下一句照样开账
        for at, what, clear in ((100, "停满", 193), (140, "抬手", 200)):      # 抬手停过，步数重新给满
            r, _ = free({at: ["停"], at + 40: ["继续"], 215: ["打开炉子"]}, first="放到炉子", limit=300)
            ok(f"{what}的时候喊停再继续：不补，后一句不在表里，喂真的", late(r) == [] and heard(r, "clear") == [clear] and seen(r, "open", out=None) == [e["step"] for e in r["meta"]["events"] if e["kind"] == "reposition"] and not r["follow_a"][180:].any(), (heard(r, "clear"), seen(r, "open")))
        # 没拿稳交还以后又说话
        r, mid = free({60: ["打开炉子"], 70: ["取消"], 95: ["放到炉子"]}, first="拿起碗", world=House(1, plain=True, slips=1), limit=140)
        ok("没拿稳交还以后再说什么都接不上，账没有动", heard(r, "handback")[0] == 42 and len(seen(r, "open")) == 1 and not r["follow_a"][32:].any(), r["meta"]["diary"])
        # 同一步里又停又取消；取消以后再接
        r, _ = free({45: ["停", "取消"], 80: ["放到盘子"]}, first="放到炉子", limit=240)
        ok("同一步里又停又取消：只算取消，没有补", heard(r, "cancelled")[0] == 45 and heard(r, "paused") == [] and late(r) == [])
        far = House(1, plain=True, aside={"炉": (0.04, 0.03, 0)})
        r, _ = free({90: ["放到炉子"], 97: ["取消"], 130: ["放到盘子"]}, first="拿起碗", world=far, limit=260)
        S = r["follow_S"]
        ok("取消以后拿稳了再接：账接着用，没走完的划掉了", seen(r, "open", carried=True) == [90, 130] and np.hypot(*S[96]) > 0.005 and all((S[i] == S[96]).all() for i in range(97, 130)) and (r["follow_B"][97] == S[96]).all() and np.hypot(*r["follow_w"][96]) > 1e-3 and not r["follow_w"][97].any() and "done" in [e["kind"] for e in r["meta"]["events"]], S[96])
        # 被拒的话：账和没说过一样
        base, _ = free({90: ["放到炉子"]}, first="拿起碗", world=House(1, plain=True, aside={"炉": (0.04, 0.03, 0)}), limit=200)
        r, _ = free({90: ["放到炉子"], 97: ["打开炉子"], 101: ["拿起碗"]}, first="拿起碗", world=House(1, plain=True, aside={"炉": (0.04, 0.03, 0)}), limit=200)
        ok("被拒以后账没有串", len(heard(r, "refused")) == 2 and all(ft.same(base[k], r[k]) for k in base if k != "meta") and base["meta"]["diary"] == r["meta"]["diary"])
        # 停的时候没有活：继续不成
        r, _ = free({215: ["停"], 240: ["继续"], 260: ["取消"], 262: ["放到盘子"]}, first="放到盘子", limit=330, hook=shove(230, d=SHIFT))
        ok("停的时候手上没有活：继续不成，不补", [e["info"]["why"] for e in r["meta"]["events"] if e["kind"] == "refused"] == ["no_work"] and late(r) == [])
        # 拿起来那一刻目的地正好被抬高 33 毫米
        r, _ = free({}, first="放到盘子", limit=200, world=House(1, plain=True, aside={PLATE: (0.02, 0.01, 0)}), hook=lambda s, up, mid, w: s == 31 and w.at.__setitem__(PLATE, w.at[PLATE] + [0, 0, 0.033]))
        ok("拿起来那一刻目的地抬高了 33 毫米：照样量，不清零", seen(r, "lift") == [32] and np.allclose(r["follow_away"][31], [0.02, 0.01]), r["follow_away"][31])
        # 开头出界
        for what, aside, want in (("碗在 13 厘米外", {BOWL: (0.13, 0, 0), PLATE: (0.02, 0, 0)}, [True, False]), ("盘子在 13 厘米外", {BOWL: SHIFT, PLATE: (0.13, 0, 0)}, [False, True]), ("碗高了 21 毫米", {BOWL: (0, 0, 0.021)}, [True, False]), ("碗高了 19 毫米", {BOWL: (0, 0, 0.019)}, [False, False])):
            r, _ = free({}, first="放到盘子", limit=60, world=House(1, plain=True, aside=aside))
            ok(f"开头{what}", r["meta"]["diary"][0]["out"] == want, r["meta"]["diary"][0])
            if want == [True, False]:
                ok(f"开头{what}：碗当没偏，后来也不量", not r["follow_o"].any() and not r["follow_a"][:20].any() and seen(r, "learn", which=THING) == [])
            if want == [False, True]:
                ok(f"开头{what}：碗照修、拿得起来，盘子当没偏", seen(r, "lift") != [] and np.allclose(r["follow_o"][20], SHIFT[:2]) and not r["follow_away"].any() and np.hypot(*r["follow_S"][-1]) < 0.01, r["follow_S"][-1])
        x, y = (free({}, way, first="放到盘子", limit=80, world=House(1, plain=True, aside={BOWL: (0.13, 0, 0)}))[0] for way in (OFF, ON))
        ok("只有碗在 13 厘米外，别的都没偏：开着和关着逐字节相同", all(ft.same(x[k], y[k]) for k in x if k != "meta") and x["meta"]["samples"] == y["meta"]["samples"])
    bad += bounds() + late_done() + cut_short() + tipped() + full_up()
    return bad


def keep_going(how=nf):
    """没停就换地方：炉子偏 5 厘米，手正在往那边补，第 96 步直接说放到盘子。账接着用，没走完的也留着；要凑到的换成盘子的，手往回走。"""
    with nothing_off():
        r, _ = free({90: ["放到炉子"], 96: ["放到盘子"]}, first="拿起碗", world=House(1, plain=True, **CROSS), how=how)
    w, S, B, a, o = (r[f"follow_{c}"] for c in ("w", "S", "B", "a", "o"))
    bad = [] if seen(r, "open", carried=True) == [90, 96] and np.hypot(*w[95]) > 1e-3 else [f"没停就换地方：开账 {seen(r, 'open', carried=True)}，还没走完的 {w[95]}"]
    bad += [] if (B[96] == B[95] + ft.RATE * a[96]).all() and (w[96] == 0.6 * w[95] + 0.4 * (ft.RATE * a[96])).all() and (S[96] == S[95] + w[96]).all() and (o[96] == o[95] + w[96]).all() else ["没停就换地方：账没有接着用"]
    return bad + ([] if np.allclose(r["follow_aim"][96], 0, atol=1e-12) and np.hypot(*S[-1]) < 1e-4 and heard(r, "done") else ["没停就换地方：手没有回来，或者没放成"])


def tiny(how=nf):
    """要抓的一步挪 0.9 毫米不认，再挪 0.9 毫米，离上次认的过了 1 毫米就认，一次认到位。"""
    with nothing_off():
        r, _ = free({}, first="放到盘子", limit=40, hook=shove({3: (0.0009, 0, 0), 5: (0.0009, 0, 0)}), how=how)
    return [] if seen(r, "learn") == [6] and np.allclose(r["follow_o"][5], [0.0018, 0]) else [f"挪了不到 1 毫米：认在 {seen(r, 'learn')}"]


def bounds():
    """正好 100 毫米、正好 20 毫米不算出界，多一点点就算；动了正好 1 毫米不认；门正好 150、100 毫米不关。正式的账和核对那边的账都试。"""
    from cerebel.runtime.follow import Ledger, Row
    bad, up = [], lambda v: np.nextafter(v, 9)
    for at, want in (((0.1, 0.0, 0.0), False), ((up(0.1), 0.0, 0.0), True), ((0.0, -0.1, 0.0), False), ((0.0, 0.0, 0.02), False), ((0.0, 0.0, up(0.02)), True), ((0.0, 0.0, -0.02), False), ((0.06, 0.08, 0.02), False)):
        s = {"obj_pos": np.array([at, (0.5, 0.5, 0.0)]), "eef_pos": np.array([1.0, 0, 0]), "gripper_qpos": np.array([0.04, -0.04])}
        b = Ledger(ff.RATES)
        b.open(Row(0, ("obj_pos", (1,)), ((0.0, 0.0), (0.5, 0.5)), (0.0, 0.0)), "试", s, False, 0)
        rec = {"state_obj_pos": np.array([s["obj_pos"]] * 2), "state_eef_pos": np.array([s["eef_pos"]] * 2), "state_gripper_qpos": np.array([s["gripper_qpos"]] * 2), "follow_chunks": np.zeros((1, 8, 7), np.float32), "meta": {"state_objects": [BOWL, PLATE], "state_sites": []}}
        x = types.SimpleNamespace(rows={"who": [0], "mine": [True], "chunk": [0], "index": [0]}, resumes={}, opens={1: ("试", False)}, cmds=[None])
        y = ft.books(rec, x, {"试": (BOWL, PLATE, (PLATE,), ((0.0, 0.0), (0.5, 0.5)), (0.0, 0.0))})
        bad += [] if b.out == (want, False) and y["diary"][0]["out"] == [want, False] else [f"出界没有：{at} 该是 {want}，得 {b.out} {y['diary'][0]}"]
    for d, near, want in ((0.001, 1.0, (True, False)), (up(0.001), 1.0, (True, True)), (0.0, 0.15, (True, False)), (0.0, np.nextafter(0.15, 0), (False, False))):      # 要抓的动了多少，手离它多远 → 门开着没有，认了没有
        b = Ledger(ff.RATES)
        s = lambda x: {"obj_pos": np.array([(x, 0.0, 0.0), (0.5, 0.5, 0.0)]), "eef_pos": np.array([x + near, 0, 0]), "gripper_qpos": np.array([0.04, -0.04])}
        b.open(Row(0, ("obj_pos", (1,)), ((0.0, 0.0), (0.5, 0.5)), (0.0, 0.0)), "试", s(0.0), False, 0)
        b.push(np.array([0, 0, 0, 0, 0, 0, -1], np.float32), 1)
        b.settle(s(d), 1, -1.0, True)
        bad += [] if (b.door, bool(b.new)) == want else [f"动了 {d}、手离 {near}：门和认该是 {want}，得 {(b.door, bool(b.new))}"]
    return bad


def tuned(**kw):
    """剧本的几个数一时改掉：跑的、核的一起改。→ (给 audit 的 num, 要套的 patch)。"""
    names = {"far": "FAR_STEPS", "held": "HELD_AFTER", "near": "NEAR_AFTER", "swap": "SWAP_STEPS"}
    return ft.rules() | kw, [mock.patch.object(nd, names[k], v) for k, v in kw.items()]


def late_done():
    """该按停的时候那句已经报过做完：不按，记没停成，再走 20 步；同一步刚报的也算，早一步的照按。"""
    x, bad = line_of("moved", "held_9", ON, 0), []
    vec, world = vector(GOAL, 9, 0), lambda: House(9, plain=True)
    lift, done = (play(dict(task_of(x), batch="calm"), None, world(), dull())["meta"][k] for k in ("lines", "events"))
    L = lift[0]["lift"]
    with contextlib.ExitStack() as st_:
        for p in tuned(held=10 ** 6)[1]:
            st_.enter_context(p)
        r = play(task_of(x), vec, world(), dull())
    D = heard(r, "done")[0]
    for more, pressed in ((D - L + 5, False), (D - L, False), (D - L - 1, True)):
        num, patches = tuned(held=more)
        with contextlib.ExitStack() as st_:
            for p in patches:
                st_.enter_context(p)
            r = play(task_of(x), vec, world(), dull())
        _, d, *_ = audit(x, r, num)
        m = r["meta"]
        want = (D - 1, None) if pressed else (None, D + 20)
        ok = not d and m["pressed"] == want[0] and (pressed or (m["steps"], m["slid"]["why"], m["slid"]["pieces"]) == (want[1], "没停成", 0))
        bad += [] if ok else [f"拿起来以后第 {more} 步按停，第 {D} 步报做完：按在 {m['pressed']}，走了 {m['steps']} 步，{m['slid']['why']}，{d[:2]}"]
    return bad if done else ["没有报做完"]


def full_up():
    """走到整局的步数上限：当步结束，没报做完就算没做成，记步数满。上限一时改成 200。"""
    x = line_of("calm", "wait_1", ON, 0)
    with mock.patch.object(nd, "MOST", 200):
        r = play(task_of(x), None, House(1, plain=True), Walker(never=True))
    _, d, _, s, b = audit(x, r)
    y = s and ft.arm(r, x, s, b)
    return [] if not d and (r["meta"]["finish"], len(r["action_cmd"]), y["won"], y["kind"]) == ("max_total_steps", 200, False, "步数满") else [f"步数上限：{r['meta']['finish']}，{d[:2]}"]


def cut_short():
    """停以前自己认过：和旧记录只比到认的前一步，还得一样；认的那一步起账就不同了。"""
    x = line_of("calm", "near_1", ON, 0)
    world = lambda: House(1, plain=True, tip=(BOWL, 5, None))
    r, old = play(task_of(x), None, world(), dull()), play_n(n_task(HERE, "walk", 1, 0), world(), dull())
    _, d, _, s, b = audit(x, r)
    more, c, cut = ft.front(r, old, x, s, b)
    return [] if not d and not more and (c, cut) == (4, True) and seen(r, "learn")[0] == 5 and not ft.same(r["follow_aim"][:5], old["walk_S"][:5]) else [f"停以前认过：{d[:2]} {more[:2]} 比到 {c}，{cut}"]


def tipped():
    """碰倒：垂直挪 21 毫米算，水平正好 20 毫米算，19.9 不算；绕竖直轴转多少都不算，歪 30.1 度算、29.9 不算；剧本要动的不看。"""
    q = lambda v: Rotation.from_rotvec(np.radians(v)).as_quat()
    bad = []
    for what, d, turn, want in (("垂直 21 毫米", (0, 0, 0.021), (0, 0, 0), True), ("水平 20 毫米", (0.02, 0, 0), (0, 0, 0), True), ("水平 19.9 毫米", (0.0199, 0, 0), (0, 0, 0), False), ("绕竖直轴转 170 度", (0, 0, 0), (0, 0, 170), False), ("歪 30.1 度", (0, 0, 0), (30.1, 0, 0), True), ("歪 29.9 度", (0, 0, 0), (0, 29.9, 0), False)):
        for o, free_, count in ((CHEESE, (BOWL,), want), (BOWL, (BOWL,), False)):
            O, Q = np.zeros((3, 4, 3)), np.tile([0, 0, 0, 1.0], (3, 4, 1))
            O[2, OBJECTS.index(o)], Q[2, OBJECTS.index(o)] = d, q(turn)
            got = ft.knocked({"state_obj_pos": O, "state_obj_quat": Q, "meta": {"state_objects": OBJECTS}}, free_)
            bad += [] if got == (count, count) else [f"碰倒：{what}，{o} 得 {got}"]
    return bad


# ======================================================================
# 检查五：继续的头一步就合爪（拿着东西的是张爪），补完还欠多少。两份统计程序都和手算的比
# ======================================================================
RECOUNT = Path(__file__).resolve().parents[3] / "scripts/gen2_inflow_recount.py"
# 手算（毫米）：东西偏 (5.4, 0)，策略发一步，还没凑的 5.4 除以 13.5，正好多加 0.4，账上当步走 0.4 × 5.4 = 2.16；接着停一步，没走完的划掉，已经多走的是 (2.16, 0)；停着的时候东西挪到偏 (32.16, −40)；
# 继续，先补量，要凑到的换成 (32.16, −40)，还差 (30, −40)，正好 50。读成补量以前的，就是 5.4 − 2.16 = 3.24。
OWES, OWES_OLD = 50.0, 3.24
LATE = {                                                            # 哪一种: (哪一格, 哪条指令, 挪的是哪样, 每一步谁发的, 每一步的爪子, 停以前是第几行)
    "空着手，继续的头一步就合爪": (("moved", "near_1"), 1, BOWL, (0, 1, 0), (-1, 0, 1), 1),
    "拿着东西，继续的头一步就张爪": (("moved", "held_9"), 9, PLATE, (0, 0, 1, 0), (1, 1, 0, -1), 2)}
READ_OLD = {"stats": (ft.__file__, [("now[-1] if now else ", "")]),      # 改回原来的读法：上一步末的，还没有补
            "recount": (RECOUNT, [("                owe[s] = 1000 * far2(aim - S) ", "                pass  "), ("            S = S + w\n", "            S = S + w\n            owe[s] = 1000 * far2(aim - S)\n"), ("owe[to]", "owe[to - 1]")])}


def reading(which, old=False):
    """一份统计程序，照文件现读；old：改回原来的读法。每处原文只许有一处。"""
    file, pairs = READ_OLD[which]
    text = Path(file).read_text()
    for a, b in pairs if old else ():
        if text.count(a) != 1:
            raise RuntimeError(f"要改的那句有 {text.count(a)} 处：{a[:60]}")
        text = text.replace(a, b)
    m = types.ModuleType(f"读法_{which}")
    m.__file__ = str(file)
    exec(compile(text, f"<{which}>", "exec"), m.__dict__)
    return m


def late_record(kind):
    """→ 只有几步的一份记录，每一格都是手写的。行 = 做完第几步。手在碗上方 12 厘米，门第一步就关了；拿着的那种，第一步就抬高了 44 毫米，离盘子 6.4 厘米。"""
    _, k, moved_, who, jaw, p = LATE[kind]
    T, (thing, goal, _, old, high) = len(who), ft.places()[TEXTS[k]]
    O, S = np.tile([[OLD[o] for o in OBJECTS]], (T + 1, 1, 1)), np.zeros((T + 1, len(SITES), 3))
    a, b = np.r_[old[0], high[0]], np.r_[old[1], high[1]]
    O[:, OBJECTS.index(thing)] = a
    if goal in OBJECTS:
        O[:, OBJECTS.index(goal)] = b
        O[1:, OBJECTS.index(thing)] = b + [-0.05, 0, 0.04]
    else:
        S[:, SITES.index(goal)] = b
    at = O[:, OBJECTS.index(moved_)]
    at[:p + 1] += [0.0054, 0, 0]
    at[p + 1:] += [0.03216, -0.04, 0]
    raw = np.zeros((T, 7), np.float32)
    raw[:, 6] = jaw
    ask = [i for i in range(T) if who[i] == nf.POLICY and (i == 0 or who[i - 1] != nf.POLICY)]      # 每段策略发的，从新的一口用起
    chunks, index = np.zeros((len(ask), 8, 7), np.float32), np.zeros(T, int)
    for n, i in enumerate(ask):
        j = i
        while j < T and who[j] == nf.POLICY:
            chunks[n, j - i], index[j] = raw[j], j - i
            j += 1
    return {"state_eef_pos": O[:, OBJECTS.index(thing)] + [0, 0, 0.12], "state_eef_quat": np.tile([0, 0, 0, 1.0], (T + 1, 1)), "state_obj_pos": O, "state_obj_quat": np.tile([0, 0, 0, 1.0], (T + 1, len(OBJECTS), 1)), "state_site_pos": S, "state_gripper_qpos": np.tile([0.02, -0.02], (T + 1, 1)), "action_cmd": raw.astype(float), "stage": np.zeros(T, np.int8), "follow_who": np.array(who, np.int8), "follow_index": index, "follow_chunks": chunks, "follow_pred": np.zeros((T, 6), bool),
            "follow_cap_bodies": np.array(BODIES), "follow_cap_contact_step": np.zeros(0, int), "follow_cap_contact_body": np.zeros((0, 2), int), "meta": {"state_objects": OBJECTS, "state_sites": SITES}}


def late_owed(kind, stats, recount):
    """→ (inflow_stats 数出来还欠几毫米, 另写的那份数出来的)。每份都只许补过一次。"""
    key, k, _, who, jaw, p = LATE[kind]
    rec, T = late_record(kind), len(who)
    ask = np.cumsum([w == nf.POLICY and (i == 0 or who[i - 1] != nf.POLICY) for i, w in enumerate(who)]) - 1
    x = types.SimpleNamespace(rows={"who": who, "mine": [True] * T, "chunk": ask.tolist(), "index": rec["follow_index"].tolist()}, resumes={T: p}, opens={1: (TEXTS[k], False)}, cmds=list(rec["action_cmd"]),
                              marks={0: {"from": 0, "text": TEXTS[k], "shut": jaw.index(1) + 1}}, plot=types.SimpleNamespace(pressed=p))
    b = stats.books(rec, x, stats.places())
    (a,) = [stats.mended(rec, {}, x, b, e) for e in b["diary"] if e["what"] == "learn" and e["late"]]
    with tempfile.TemporaryDirectory() as d:
        np.savez(Path(d) / "a.npz", **{c: v for c, v in rec.items() if c != "meta"}, meta=np.array(json.dumps(rec["meta"])))
        (c,), *_ = recount.Run(Path(d) / "a.npz", key, "on", None).ledger()
    return a[1], c[1]


def owing():
    """→ [哪里不对]。现在的读法两份都要是 50；改回原来的读法，两份、两种都要查得出（数成 3.24）。"""
    now, was = ([reading(w, old) for w in ("stats", "recount")] for old in (False, True))
    close = lambda v, want: abs(v - want) < 1e-9
    bad = []
    for kind in LATE:
        bad += [f"{kind}，{w}：该欠 {OWES}，数成 {v}" for w, v in zip(("stats", "recount"), late_owed(kind, *now)) if not close(v, OWES)]
        bad += [f"{kind}，{w}：改回原来的读法没有查出来，数成 {v}" for w, v in zip(("stats", "recount"), late_owed(kind, *was)) if close(v, OWES) or not close(v, OWES_OLD)]
    return bad


# ======================================================================
# 故意弄错一：源码改一处再跑，记的和跑的一致，正式的核法要抓得住
# ======================================================================
SOURCE = {"follow": "cerebel.runtime.follow", "flow": "cerebel.evaluation.follow_flow", "wire": "cerebel.evaluation.inflow"}


def broken(file, *pairs):
    """→ 接线的模块，里面用的是改过的那一份。每处原文只许有一处。"""
    import importlib.util
    import sys
    made = {}
    for key, name in SOURCE.items():
        text = Path(importlib.util.find_spec(name).origin).read_text()
        for a, b in pairs if key == file else ():
            if text.count(a) != 1:
                raise RuntimeError(f"要改的那句有 {text.count(a)} 处：{a[:60]}")
            text = text.replace(a, b)
        m = made[name] = types.ModuleType(name)
        m.__file__ = str(name)
        with mock.patch.dict(sys.modules, {**made}):                # 数据类要按名字找到自己的模块；后面的模块用的是前面改过的那一份
            exec(compile(text, f"<改过的 {name}>", "exec"), m.__dict__)
    return made[SOURCE["wire"]]


class Trial(NamedTuple):
    """在哪一格上试。world：假世界另给什么；num：剧本的数一时改成多少；vec：滑多少，不给就照 N。"""
    batch: str = "moved"
    cell: str = "near_1"
    way: str = ON
    e: int = 0
    world: dict = {}
    num: dict = {}
    vec: tuple = None
    policy: dict = {}


def trial(z, how=nf):
    """→ ({抓住的是哪几条}, 问题, 记录)。"""
    x = line_of(z.batch, z.cell, z.way, z.e)
    vec = z.vec or x["slide"] and vector(x["slide"][0], x["slide"][1], z.e)
    num, patches = tuned(**z.num)
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        rec = play(task_of(x), vec, House(x["scene"], **{"plain": True, **z.world}), Walker(**{"noise": 0.05, "eye": 0.05, **z.policy}), how)
    rules_, bad, *_ = audit(x, rec, num, vec=vec)
    return rules_, bad, rec


T_ = Trial
MUTANTS = {
    "新开账没有清零": ("follow", [("if not carried or row is None:", "if row is None:")], T_("calm", "chain_2_1", world=CROSS | {"aside": {"柜": (0.03, 0.03, 0)}}), "账"),
    "移位没走完就开账": ("follow", [("        if c.instr_step == 0:\n", "        if c.instr_step == 0 and self.book.row is not None and self.book.diary[-1].get('early') != c.step:\n"), ("        ev = super().observe(state)\n", "        ev = super().observe(state)\n        c = self.core\n        if c.instr_step == 0 and c.repositioning and self.book.live and c.instruction in self.table:\n            self.book.open(self.table[c.instruction], c.instruction, state, False, c.step)\n")], T_("moved", "chain_9_2"), "账"),
    "拿着换地方时清了账": ("follow", [("if not carried or row is None:", "if True:")], T_("moved", "start_9"), "账"),
    "拿着换地方时动了碗的减数": ("follow", [("            self.lifted = step if self.lifted is None else self.lifted\n", "            self.lifted = step if self.lifted is None else self.lifted\n            self.o = self.off(0, held)\n")], T_("moved", "start_9"), "账"),
    "没停就换时把没走完的划掉了": ("follow", [("        if carried:\n            self.lifted", "        if carried:\n            self.B, self.w = self.S, np.zeros(2)\n            self.lifted")], keep_going, "边上的情形"),
    "还用旧目的地的偏差": ("follow", [("        self.away = self.off(1, goal)\n        self.goals = deque([self.away] * FRAMES, maxlen=FRAMES)\n        self.note(step, \"open\"", "        self.away = self.away if carried else self.off(1, goal)\n        self.goals = deque([self.away] * FRAMES, maxlen=FRAMES)\n        self.note(step, \"open\"")], T_("moved", "wait_9"), "账"),
    "换完没看门": ("follow", [("if self.over is not None or np.linalg.norm(held - goal) < self.r.next:\n            self.shut(GOAL, step, \"一开始就近\")", "if False:\n            pass")], T_("calm", "wait_9", world=NEAR_PLATE), "账"),
    "停住的步还在加，账上": ("follow", [("        self.u = self.a = np.zeros(2)\n        self.B, self.w = self.S, np.zeros(2)", "        self.B, self.w = self.S, np.zeros(2)")], T_("calm", "near_1", world={"aside": {BOWL: (0.04, 0.02, 0)}}, num={"near": 1}), "停着的步还在加"),
    "停住的步还在加，命令上": ("follow", [("            self.book.rest()\n            return cmd", "            self.book.rest()\n            return type(cmd)(dpos=cmd.dpos + np.array([0.001, 0.0, 0.0]), drot=cmd.drot, gripper=cmd.gripper)")], T_("calm", "near_1"), "停住、移位的命令"),
    "没划掉没走完的": ("follow", [("        self.B, self.w = self.S, np.zeros(2)\n", "")], T_("calm", "near_1", world={"aside": {BOWL: (0.04, 0.02, 0)}}, num={"near": 1}), "账"),
    "停住、等着、退开的爪子命令当成了策略的": ("follow", [("self.jaw if self.by_policy else None", "self.jaw")], T_("calm", "wait_1", world={"thin": (30, 35)}), "账"),
    "几个记号没有只看策略发的": ("wire", [("        if self.by == POLICY:\n            x[\"took\"] += 1", "        if x is not None:\n            x[\"took\"] += 1")], T_("calm", "wait_1"), "谁发的"),
    "停着的时候认了拿起来": ("follow", [("elif grip is not None and self.up(state):", "elif self.up(state):")], T_("calm", "near_1", num={"near": 17}, world={"hand_moves": (0, 0, 0.012)}), "账"),
    "继续时没补量": ("follow", [("        if self.row is None:\n            return\n        moved", "        if True:\n            return\n        moved")], T_(), "账"),
    "停以前推开的也补": ("follow", [(" and size(f(state)[:2] - f(at)[:2]) > self.r.dead", "")], T_("calm", "near_1", world={"tip": (BOWL, 13, None)}), "账"),
    "已经合过爪还补": ("follow", [("self.lifted is None and not self.closed and", "self.lifted is None and")], T_("calm", "near_1", num={"near": 14}, world={"tip": (BOWL, 40, None), "slick": True}), "账"),
    "补量只换了一帧": ("follow", [("self.marks, self.mended = deque([(s, self.o) for s, _ in self.marks], maxlen=FRAMES), True", "self.marks[-1], self.mended = (self.S, self.o), True")], T_(), "喂的五样"),
    "补量只换了一帧，目的地": ("follow", [("self.goals, self.mended = deque([self.away] * FRAMES, maxlen=FRAMES), True", "self.goals[-1], self.mended = self.away, True")], T_("moved", "held_9", num={"held": 24}), "喂的五样"),
    "补量以后把门也开了": ("follow", [("            self.take(self.thing(state), step, late=True)\n", "            self.take(self.thing(state), step, late=True)\n            self.door = True\n")], T_(), "账"),
    "开头太远照修": ("follow", [("size(at[:2] - np.asarray(self.row.old[i])) > self.r.far", "False")], T_("calm", "wait_9", world={"aside": {BOWL: (0.13, 0, 0)}}), "账"),
    "开头太高照修": ("follow", [("abs(at[2] - self.row.high[i]) > self.r.tall", "False")], T_("calm", "wait_9", world={"aside": {BOWL: (0.02, 0, 0.021)}}), "账"),
    "句中又判了一次界": ("follow", [("np.zeros(2) if self.out[i] else", "np.zeros(2) if self.beyond(i, at) else")], T_(vec=(0.12, 0.0)), "账"),
    "不在表里的也修": ("follow", [("self.table.get(c.instruction)", "self.table.get(c.instruction, next(iter(self.table.values())))")], T_("calm", "wait_1"), "账"),
    "#5 查成了 #1 那行": ("flow", [("5: Job(BOWL, TOP, JOBS[2].sites, (mm(-88.23, -0.20), mm(26.66, -255.09)))", "5: JOBS[1]")], T_("moved", "start_5"), "账"),
    "“拿起碗”查错了行": ("follow", [("self.table.get(c.instruction)", "self.table.get(getattr(c, 'text', c.instruction))")], T_("moved", "start_9"), "账"),
    "关着也走了新代码": ("wire", [("layer(kit, scene) if t[\"way\"] == nd.ON else Waiting", "layer(kit, scene)")], T_("moved", "start_9", OFF), "账"),
    "接的两格被前一句的合爪截住": ("wire", [("self.glide_eye.lines.get(x.line, {})", "self.glide_eye.lines.get(0, {})")], T_("moved", "chain_9_2"), "滑"),
    "一支的滑错了一步": ("wire", [("first < s <= first + nd.PIECES", "first < s - 1 <= first + nd.PIECES")], T_("moved", "far_1"), "滑"),
    "停的头一步就滑": ("wire", [("self.glide_script.pressed + nd.AFTER_STOP", "self.glide_script.pressed")], T_("moved", "far_1"), "滑"),
    "合过爪还接着滑": ("wire", [(" and self.glide_mark() is None", "")], T_("moved", "far_1", num={"far": 26}), "滑"),
    "滑的时候把高度也动了": ("wire", [("np.array([vector[0], vector[1], 0.0])", "np.array([vector[0], vector[1], 0.001])")], T_("moved", "far_1"), "滑"),
    "停晚了一步": ("wire", [("step == a[\"near\"] + nd.NEAR_AFTER", "step == a[\"near\"] + nd.NEAR_AFTER + 1")], T_(), "谁发的"),
    "少停了一步就继续": ("wire", [("step == self.pressed + nd.HOLD", "step == self.pressed + nd.HOLD - 1")], T_(), "谁发的"),
    "说放到哪儿早了一步": ("wire", [("step == self.f + nd.WAIT", "step == self.f + nd.WAIT - 1")], T_("calm", "wait_1"), "谁发的"),
    "从报拿稳那一步数起": ("wire", [("self.f = info[\"stopped_at\"]", "self.f = ev.step")], T_("calm", "wait_1"), "收尾"),
    "最后一句做完就结束": ("wire", [("step >= self.end + nd.TAIL", "step >= self.end")], T_("calm", "near_1"), "收尾"),
    "交还以后没有结束": ("wire", [("elif ev.kind in (\"handback\", \"refused\"):", "elif ev.kind == \"没有\":")], T_("calm", "near_1", world={"slick": True}), "收尾"),
    "已经近了还照旧认": ("follow", [("np.linalg.norm(state[\"eef_pos\"] - held) < self.r.near", "False")], T_(), "账"),
    "动了一点点就认": ("follow", [("size(held[:2] - self.seen) > self.r.dead", "size(held[:2] - self.seen) > 0")], tiny, "边上的情形"),
    "张爪以后还在加": ("follow", [("self.lifted is not None and self.over is None and raw[6] < 0", "False")], T_("moved", "held_9"), "账"),
    "每步多加了一倍": ("follow", [("        out = np.clip(base + u, -1, 1)\n", "        out = np.clip(base + 2 * u, -1, 1)\n")], T_("moved", "far_1"), "账"),
    "策略原来的命令被改过再记": ("wire", [("self.tap.chunks[self.k][i].copy()", "self.tap.chunks[self.k][i] * np.float32(1.0000001)")], T_("moved", "far_1"), "实发的"),
    "第几口记错了": ("wire", [("np.int16(self.k if mine else 0)", "np.int16(max(self.k - 1, 0) if mine else 0)")], T_("calm", "near_1"), "谁发的"),
    "扔掉的没有记": ("wire", [("        self.lost.append([self.k, CHUNK - self.left, CHUNK - 1, step])\n", "")], T_("calm", "near_1"), "谁发的"),
    "点是执行以后读的": ("wire", [("            return one(*a, **kw)\n", "            return one(*a, **kw)\n", )], T_("calm", "near_1"), "控制器的点"),
}
MUTANTS["点是执行以后读的"] = ("wire", [("self.glide_points.append(np.array(sim.data.site_xpos[site]))", "self.glide_points.append(np.array(sim.data.site_xpos[site]) + 1e-10)")], T_("calm", "near_1"), "控制器的点")


def mutants(name):
    """→ (抓住没有, 哪几条抓住的)。没有改过的同一局要一条都不抓。"""
    quiet()
    file, pairs, z, rule = MUTANTS[name]
    if callable(z):
        base, bad = z(), z(broken(file, *pairs))
        return not base and bool(bad), [rule]
    _, base, _ = trial(z)
    if base:
        return False, [f"没改过的就有问题：{base[:2]}"]
    try:
        rules_, bad, _ = trial(z, broken(file, *pairs))
    except Exception as e:                                          # 跑到报错的不算抓住
        return False, [f"跑到报错：{type(e).__name__} {str(e)[:80]}"]
    return bool(bad) and (rule is None or rule in rules_), sorted(rules_)


# ======================================================================
# 故意弄错二：记录被改了
# ======================================================================
up = lambda v: np.nextafter(v, np.asarray(9, np.asarray(v).dtype))
nudge = lambda key, at, how=up: lambda r: r[key].__setitem__(at, how(r[key][at]))
meta = lambda f: lambda r: f(r["meta"])
who_at = lambda r, w, n=0: int(np.flatnonzero(r["follow_who"] == w)[n])      # 第 n 个这样的步在第几行


def put(key, w, col, how=up, n=2):
    """某一种步里的第 n 个，某一列改一下。"""
    at = lambda r: who_at(r, w, n) if col == () else (who_at(r, w, n), col)
    return lambda r: r[key].__setitem__(at(r), how(r[key][at(r)]))


def widen(r):
    """action_policy 换成 float64。"""
    r["action_policy"] = r["action_policy"].astype(np.float64)


NAN = lambda v: np.nan
A_, B_, C_, D_ = ("moved", "near_1", ON), ("moved", "swap_9", ON), ("moved", "start_9", OFF), ("calm", "chain_9_2", ON)
DATA_FAULTS = {
    "策略发的步混进一个空值": (A_, put("action_policy", nf.POLICY, 3, NAN), "空值"),
    "不是策略发的那一行少一格空值": (A_, put("action_policy", nf.OUTSIDE, 5, lambda v: 0.0), "空值"),
    "实发的命令里有空值": (B_, put("action_cmd", nf.OUTSIDE, 2, NAN), "空值"),
    "action_policy 的类型变了": (C_, widen, "实发的"),
    "停住的命令差末位": (A_, put("action_cmd", nf.OUTSIDE, 0), "停住、移位的命令"),
    "停着等的命令差末位": (B_, put("action_cmd", nf.WAITED, 1), "停住、移位的命令"),
    "停满的命令差末位": (B_, put("action_cmd", nf.REST, 2), "停住、移位的命令"),
    "抬手的命令差末位": (B_, put("action_cmd", nf.LIFTING, 2), "停住、移位的命令"),
    "移位的命令差末位": (B_, put("action_cmd", nf.MOVE, 1), "停住、移位的命令"),
    "策略发的命令差末位": (A_, put("action_cmd", nf.POLICY, 0), "实发的"),
    "策略原来的差末位": (A_, put("follow_raw", nf.POLICY, 1), "实发的"),
    "整口动作差末位": (A_, nudge("follow_chunks", (3, 2, 0)), "实发的"),
    **{f"账 {c} 差末位": (A_, nudge(f"follow_{c}", (100, 1)), "账") for c in ("a", "B", "w", "S", "o", "aim", "away", "seen", "u")},
    "门记反了": (A_, nudge("follow_door", 5, lambda v: not v), "账"),
    "认了没有记成照旧认的": (A_, lambda r: r["follow_new"].__setitem__(np.flatnonzero(r["follow_new"] == 2)[0], 1), "账"),
    "账是不是当前这句的，记反了": (D_, put("follow_book", nf.MOVE, (), lambda v: True), "账"),
    "开账的步记晚了一步": (B_, meta(lambda m: m["diary"][0].update(step=1)), "账"),
    "补量没有记": (A_, meta(lambda m: m.update(diary=[d for d in m["diary"] if not d.get("late")])), "账"),
    "喂的手差末位": (A_, nudge("follow_hand", (4, 1, 0)), "喂的五样"),
    "喂的东西的摘要": (A_, meta(lambda m: m["feeds"][3].update(objects="x")), "喂的五样"),
    "谁发的记错一步": (B_, put("follow_who", nf.WAITED, (), lambda v: nf.REST), "谁发的"),
    "扔掉的少记一个": (A_, meta(lambda m: m["dropped"][0].__setitem__(1, m["dropped"][0][1] + 1)), "谁发的"),
    "采样时的历史变了": (A_, meta(lambda m: m["samples"][4].update(hist="x")), "真的历史、当前状态"),
    "叫模型以后真的历史变了": (B_, meta(lambda m: m["calls"][-1].update({"hist after": "x"})), "真的历史、当前状态"),
    "随机流不是这个种子的": (B_, meta(lambda m: m["samples"][0].update(noise="x")), "随机流"),
    "随机流没有往前走": (A_, meta(lambda m: m["samples"][2].update(noise=m["samples"][1]["noise"])), "随机流"),
    "平移以前的状态差末位": (A_, nudge("follow_slide_before", (3, 1)), "滑"),
    "平移以后差末位": (A_, nudge("follow_slide_after", (3, 10)), "滑"),
    "滑的时候朝向也动了": (A_, nudge("follow_slide_after", (3, 14)), "滑"),
    "滑的步记错": (A_, nudge("follow_slide_step", 2, lambda v: v + 1), "滑"),
    "为什么停记错": (A_, meta(lambda m: m["slid"].update(why="合过爪了")), "滑"),
    "控制器的点差 2e-9 毫米": (A_, nudge("follow_point", (7, 1), lambda v: v + 2e-12), "控制器的点"),
    "策略原来的有一步超过 1": (A_, put("follow_raw", nf.POLICY, 4, lambda v: np.float32(1.01)), "策略原来的超过 ±1"),
    "报的事少了一件": (B_, meta(lambda m: m["events"].pop()), "报的事"),
    "两件报的事次序反了": (B_, meta(lambda m: m["events"].__setitem__(slice(0, 2), m["events"][:2][::-1])), "报的事"),
    "回的话变了": (B_, meta(lambda m: m["told"][1].update(text="好")), "回的话"),
    "手的状态记错": (B_, nudge("hand", 60, lambda v: 0), "手和停住"),
    "停的第几步记错": (A_, put("pause", nf.OUTSIDE, (), lambda v: v + 1), "手和停住"),
    "停点记错": (A_, meta(lambda m: m.update(pressed=m["pressed"] + 1)), "停和滑"),
    "停住等的那一步记成报拿稳那一步": (B_, meta(lambda m: m.update(picked_from=m["picked_from"] + 10)), "停和滑"),
    "怎么结束的记错": (A_, meta(lambda m: m.update(finish="退出")), "收尾"),
    "走了几步记错": (A_, meta(lambda m: m.update(steps=m["steps"] - 1)), "长度"),
    "谓词从来没有成立": (B_, lambda r: r["follow_pred"].__setitem__((slice(None), 4), False), "收尾"),
    "少了一列": (A_, lambda r: r.pop("follow_S"), "长度"),
    "状态里有坏数": (A_, nudge("state_site_pos", (50, 6, 0), NAN), "空值"),
    "摆的向量记错": (("moved", "start_9", ON), meta(lambda m: m["placed"].update(offset=[0.0, 0.05])), "摆场景"),
    "关着的那支多了账": (C_, lambda r: r.update(follow_B=np.zeros((len(r["action_cmd"]), 2))), "账"),
}


@cache
def sound_one(batch, cell, way):
    x = line_of(batch, cell, way, 0)
    vec = x["slide"] and vector(x["slide"][0], x["slide"][1], 0)
    return x, vec, play(task_of(x), vec, House(x["scene"], plain=True), Walker())


def copied(rec):
    return {k: json.loads(json.dumps(v)) if k == "meta" else v.copy() for k, v in rec.items()}


def data_fault(name):
    quiet()
    key, change, rule = DATA_FAULTS[name]
    x, vec, rec = sound_one(*key)
    if audit(x, copied(rec), vec=vec)[1]:
        return False, ["没改过的就有问题"]
    r = copied(rec)
    change(r)
    try:
        rules_, *_ = audit(x, r, vec=vec)
    except Exception as e:
        return False, [f"跑到报错：{type(e).__name__} {str(e)[:80]}"]
    return rule in rules_, sorted(rules_)


# ---------------- 甲的、前段的、两支之间的 ----------------
def pair_faults(_=None):
    """和旧记录比的几条：没改过的都过，改一处都抓得住。→ [(名称, 抓住没有)]。"""
    quiet()
    t = next(t for t in gd.tasks("main") if (t["way"], t["slide"], t["instr"], t["episode"]) == (gd.AGAIN, THING, 1, 0))
    vec, f = vector(THING, 1, 0), next(t for t in FEEL() if (t["instr"], t["episode"]) == (6, 0))
    times, seed = clock("stop", 3)
    S, F_, O = (play_single(t, vec), play_p(t, vec)), (play_apart(f), play_feel(f)), (play_off(times, 3, seed), play_entry(times, 3, seed))
    x, y = line_of("calm", "near_1", OFF, 0), line_of("moved", "start_1", ON, 0)
    X = {k["way"] + k["cell"]: (k, play(task_of(k), k["slide"] and vector(THING, 1, 0)), old_of(k)) for k in (x, y)}

    def first(line, pair, change, side=0):
        a, b = copied(pair[0]), copied(pair[1])
        change((a, b)[side])
        got = ft.one_old(a, line, b, REGIONS, PLACES(), times, fresh())
        return {r for r, _ in got["bad"]}

    def near_(k, change, side=0):
        line, a, b = X[k]
        a, b = copied(a), copied(b)
        got = ft.one(a, line, line["slide"] and vector(THING, 1, 0), REGIONS, PLACES(), ft.rules(), fresh())
        change((a, b)[side])
        return {r for r, _ in ft.front(a, b, line, got["x"], got["b"])[0]} | {r for r, _ in ft.matched(b, line)}
    same_ = lambda r: None
    single, apart, off = {"batch": "single"}, {"batch": "apart"}, {"batch": "off"}
    WHOLE, FRONT = "和旧记录逐位相同", "和旧记录的前段"
    out = [("没改过的，甲三种都过", not first(single, S, same_) and not first(apart, F_, same_) and not first(off, O, same_)), ("没改过的，前段都过", not near_("offnear_1", same_) and not near_("onstart_1", same_))]
    out += [(n, WHOLE in first(*z)) for n, z in (("single 的状态差末位", (single, S, nudge("state_eef_quat", (60, 1)))), ("P 的旧记录变了", (single, S, nudge("cap_q", (3, 3)), 1)), ("single 的 meta 变了", (single, S, meta(lambda m: m["heard"]["news"].pop()))), ("apart 的状态差末位", (apart, F_, nudge("flat", (-1, 5)))), ("off 的状态差末位", (off, O, nudge("state_eef_pos", (-1, 0)))),
                                                     ("off 的空值行少一行", (off, O, lambda r: r["action_policy"].__setitem__(who_at(r, nf.OUTSIDE), 0))), ("off 回的话变了", (off, O, meta(lambda m: m["told"][0].update(text="嗯")))), ("off 的谓词列变了", (off, O, nudge("pred9", -1, lambda v: not v))))]
    out += [("P 的账和这次的不同", "P 的账和这次的相同" in first(single, S, nudge("follow_S", (40, 0)))), ("表外的多加了一步", "不在表里的也修" in first(apart, F_, nudge("follow_a", (4, 0), lambda v: 0.1))), ("off 的停住命令差末位", "停住、移位的命令" in first(off, O, lambda r: r["action_cmd"].__setitem__((who_at(r, nf.OUTSIDE), 0), up(r["action_cmd"][who_at(r, nf.OUTSIDE), 0]))))]
    out += [(n, FRONT in near_(*z)) for n, z in (("前段的状态差末位", ("offnear_1", nudge("state_obj_pos", (3, 1, 0)))), ("前段最后一行也比了", ("offnear_1", lambda r: nudge("state_eef_pos", (r["meta"]["pressed"], 0))(r))), ("前段的策略原来的", ("onstart_1", nudge("follow_raw", (2, 2)))), ("前段的随机流", ("onstart_1", meta(lambda m: m["samples"][1].update(noise="x")))), ("前段的账", ("onstart_1", nudge("follow_B", (6, 0)))), ("前段喂的", ("onstart_1", meta(lambda m: m["feeds"][1].update(proprio="x")))))]
    out += [("停点以后的不同不算", not near_("offnear_1", lambda r: nudge("state_eef_pos", (r["meta"]["pressed"] + 1, 0))(r))), ("对照配错了编号", "旧记录配没配对" in near_("offnear_1", meta(lambda m: m.update(episode=1, seed=m["seed"] + 1)), 1)), ("对照拿了别的做法", "旧记录配没配对" in near_("onstart_1", meta(lambda m: m.update(way="now")), 1))]
    a, b = (copied(sound_one("calm", "wait_9", w)[2]) for w in (OFF, ON))
    out += [("两支之间没改过的过", not ft.twins(a, b))]
    for n, change in (("起点", nudge("state_obj_pos", (0, 2, 1))), ("种子", meta(lambda m: m.update(seed=1))), ("设施", nudge("fixture_pos", (0, 0))), ("向量", meta(lambda m: m["slid"].update(piece=[0, 0, 0])))):
        c = copied(b)
        change(c)
        out.append((f"两支之间{n}不同", bool(ft.twins(a, c))))
    return out


# ======================================================================
# 合起来
# ======================================================================
IDS = 40


def items(n_jobs=14, ids=IDS, talks=600):
    """→ [(名称, 过没过, 说明)]。"""
    from multiprocessing import Pool
    total = lambda R: sum((r for r in R), Counter())
    with Pool(n_jobs) as pool:
        A = pool.map(clean, range(ids), chunksize=1)
        B = pool.map(saves, range(12), chunksize=1)
        C = pool.map(chatter, range(talks), chunksize=4)
        E, W = pool.apply(edges), pool.apply(owing)
        M, D, P_ = pool.map(mutants, MUTANTS, chunksize=1), pool.map(data_fault, DATA_FAULTS, chunksize=1), pool.apply(pair_faults)
    flat = lambda R: [y for x in R for y in x]
    a, went = flat(x for x, _ in A), total(x for _, x in A)
    need = [*(f"滑：{w}" for w in ft.WHY), *(f"停在 {w}" for w in ("没拿起来", "没拿稳", "放超时", "没退开", "被拒")), "补量", "照旧认", "开账：接着", "门：合过爪", "门：近了", "门：张爪", "门：一开始就近", "碰倒，末帧", "碰倒，途中", "滑的时候碰着机器人", "滑的时候碰着别的", "停以前就合了、张了", *(f"按停：{w}" for w in ("按了", "没拿起来", "没走到")), *(f"碰着：{w}" for w in (*ft.HIT_BY, "别的东西")), *(f"off 停在：{w}" for w in ("act", "wait", "rest", "lift", "reposition")), "提前截断"]
    c, heard_ = flat(x for x, _ in C), total(x for _, x in C)
    lack = [w for w in need if not went[w]]
    miss = lambda T, R: [k for k, (ok, _) in zip(T, R) if not ok]
    told = lambda T, R: "；".join(f"{k} → {' + '.join(map(str, r))}" for k, (_, r) in zip(T, R))
    return [("每一格两支、甲的三种接线，照正式的核法核，和旧接线造的旧记录比", not a and not lack, f"{ids} 个编号；问题 {a[:3] or 0}；没走到的 {lack or '没有'}；走到了：{dict(went)}"),
            ("挪了的，开着都做成、关着都做不成（没有毛病的世界，不看东西的策略）", not flat(B), f"12 个编号 × 15 格 × 两支；不对的 {flat(B)[:3] or 0}"),
            ("随便乱说，什么都没偏：开着和关着逐字节相同", not c and all(heard_[f"听到 {k}"] for k in ("refused", "ask", "paused", "unpaused", "cancelled", "handback", "clear", "done", "picked")), f"{talks} 局、{heard_['步']:,} 步；不同的 {c[:3] or 0}；{dict(heard_)}"),
            ("边上的情形，该怎样都是手算的", not E, f"不对的 {E[:4] or 0}"),
            ("继续的头一步就合爪、张爪：补完还欠多少，两份统计程序都和手算的一样，改回原来的读法都查得出", not W, f"{len(LATE)} 种 × 两份；手算 {OWES:g} 毫米，原来的读法 {OWES_OLD:g}；不对的 {W[:4] or 0}"),
            ("故意弄错一：源码改一处再跑，该抓的那一条都抓住", not miss(MUTANTS, M), f"{len(MUTANTS)} 种，没抓住的 {miss(MUTANTS, M) or 0}。{told(MUTANTS, M)}"),
            ("故意弄错二：记录被改了，该抓的那一条都抓住", not miss(DATA_FAULTS, D), f"{len(DATA_FAULTS)} 种，没抓住的 {miss(DATA_FAULTS, D) or 0}。{told(DATA_FAULTS, D)}"),
            ("和旧记录比的几条、两支之间：没改过的都过，改一处都抓得住", all(ok for _, ok in P_), f"{len(P_)} 种，不对的 {[k for k, ok in P_ if not ok] or 0}")]


def main():
    res = items()
    print("\n".join(f"{'过' if ok else '没过'} {name}" + ("" if ok else f"：{text}") for name, ok, text in res))
    if not all(ok for _, ok, _ in res):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
