"""边走边对（N）的接线：Pausable 的实验用子类，和两层只记东西的外壳（设计见 docs/gen2/walk.md 第 3 节和登记）。runtime/、J 和别的旧文件、现在的入口和流程都不动，没有别的地方用它。场景由调用方给，本模块不载入 LIBERO。

    r, full = run(scene, kit, task, text, goals, init, fixtures, log)      # 走一条基本指令；task["way"] 是 walk 就开着，是 now 就关着

Walk   从来不喊停。只收：要抓的在哪一行，目的地在哪一项、哪几行（第一行是参考点，设施连同它的标记点），两个老地方，开关。不收挪动向量，也不收场景挪没挪
  要凑到的  开始时量一次要抓的偏差（D1）；拿起来的那一刻换成目的地的，那时再量一次（D2），整局只换一次。偏差 = 现在的水平位置 − 老地方
  出命令    策略给的七维先抄一份（raw）。还欠多少 = 要凑到的 − B，换成归一化的命令，每步最多多发 PUSH，加在 x、y 上，顶满为止；没发出去的还欠着。别的五维不动。不欠了就原样发，一个数都不碰
            换过以后，策略第一次要张爪，从那一步起永久不再加
  记账      B 已经多发的最后一共会走多少，w 这一步多走多少，S 到现在多走了多少。都是照这只手的脾气算的，不看手真的到了哪里；没多发的步照样算，换的时候三个数都不清
  喂给模型  历史里的两帧：手减自己那帧的 S；要抓的减自己那帧的 o（拿起来以前是 D1，以后再加上 S 从那时变了多少）；目的地两帧都减现在的 D2。别的照真的
  关着      就是原来的 Pausable，逐位相同；D1、D2 照量照存，不进运算
  真的历史、当前状态、随机流、任务步数，一个都不改
Tap    包在策略外面，J 的那层记什么，它照样记什么；另外每次采样记模型给的整口动作，叫模型以前、以后真的历史和当前状态的摘要
Door   包在场景外面，站在环境门口：实际送进去的命令抄一份
"""
from collections import deque
from dataclasses import replace

import numpy as np

from cerebel.evaluation import align as al
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import walk_design as wd
from cerebel.evaluation.feel import frame
from cerebel.evaluation.redirect import FRAME_KEYS, digest
from cerebel.evaluation.stopgo import run_basic
from cerebel.obs.libero_goal import build_obs, stack_states, token_obs
from cerebel.protocols import PolicyAction
from cerebel.runtime.pause import Pausable

COLUMNS = ("raw", "u", "a", "B", "w", "S", "over")                  # 每步记的：策略给的，想多发、真的多发，走完以后的三本账，永久不加了没有


class Walk(Pausable):
    def __init__(self, inner, *, thing, goal, old, on=False, **kw):
        super().__init__(inner, **kw)
        if self.core.obs_transform is not None:
            raise ValueError("中间层另有观测变换：没有核过两样一起用")
        if self.max_pos != wd.REACH:
            raise ValueError(f"命令 ±1 是 {self.max_pos} 米，不是 {wd.REACH}：账是照这只手量的")
        self.on, self.thing, self.goal, self.old = on, thing, (goal[0], list(goal[1])), [np.array(v, float) for v in old]
        self.real, self.core.policy_obs = self.core.policy_obs, self.look

    def reset(self, state, seed):
        super().reset(state, seed)
        zero = np.zeros(2)
        self.z0, self.grip = float(state["obj_pos"][self.thing][2]), 0.0      # 起始高度；上一条实际发的爪子命令
        self.first, self.away = self.off_thing(state), [self.off_goal(state)]      # D1；D2 量过的几次，最后一个是现在有效的
        self.aim, self.changed, self.over = self.first, None, None  # 要凑到的；第几步换的；从第几步起永久不加
        self.B, self.w, self.S, self.o = zero, zero, zero, self.first
        self.marks = deque([(zero, self.first)] * 2, maxlen=2)      # 历史里那两帧各自的 S、o
        self.rows = []

    # ---------------- 量 ----------------
    def off_thing(self, state):
        return state["obj_pos"][self.thing, :2] - self.old[0]

    def off_goal(self, state):
        key, rows = self.goal
        return state[key][rows[0], :2] - self.old[1]

    def lifted(self, state):
        q = state["gripper_qpos"]
        return self.grip > 0 and float(state["obj_pos"][self.thing][2]) - self.z0 > ad.LIFT and q[0] - q[1] >= ad.GRIP_MIN

    # ---------------- 出命令 ----------------
    def act(self):
        cmd = super().act()
        if not isinstance(cmd, PolicyAction):
            raise RuntimeError("边走边对从来不停，却发了别的命令")
        self.raw, self.u, self.a = np.array(cmd.vec), np.zeros(2), np.zeros(2)
        if not self.on:
            return cmd
        if self.changed is not None and self.over is None and self.raw[6] < 0:
            self.over = self.step + 1
        owe = self.aim - self.B
        if self.over is not None or np.hypot(owe[0], owe[1]) <= wd.DONE:
            return cmd
        u = owe / wd.UNIT
        r = np.hypot(u[0], u[1])
        if r > wd.PUSH:
            u = u * (wd.PUSH / r)
        base = np.clip(self.raw[:2].astype(np.float64), -1, 1)
        out = np.clip(base + u, -1, 1)
        self.u, self.a = u, out - base
        return PolicyAction(np.concatenate([out, self.raw[2:].astype(np.float64)]))

    def sent(self, cmd):
        super().sent(cmd)
        self.grip = float(cmd[-1])

    # ---------------- 走完一步 ----------------
    def observe(self, state):
        ev = super().observe(state)
        if self.on:
            d = wd.UNIT * self.a
            self.B = self.B + d
            self.w = wd.KEEP * self.w + wd.GET * d
            self.S = self.S + self.w
            if self.changed is not None:
                self.o = self.o + self.w
            elif self.lifted(state):
                self.changed = self.step
                self.away.append(self.off_goal(state))
                self.aim = self.away[-1]
        self.marks.append((self.S, self.o))
        self.rows.append((self.raw, self.u, self.a, self.B, self.w, self.S, self.over is not None))
        return ev

    # ---------------- 喂 ----------------
    def look(self):
        """这一次采样喂给模型的（未加 batch 维）。"""
        if not self.on:
            return self.real()
        (key, rows), out = self.goal, []
        for f, (s, o) in zip(self.core.hist.frames, self.marks):
            g = frame(f)
            g["eef_pos"][:2] -= s
            g["obj_pos"][self.thing, :2] -= o
            g[key][rows, :2] -= self.away[-1]
            out.append(g)
        return token_obs(build_obs(stack_states(out)), self.core.instr_vec, self.core.name_emb, self.core.cfg)

    # ---------------- 记 ----------------
    def arrays(self):
        return {f"walk_{k}": np.array(v) for k, v in zip(COLUMNS, zip(*self.rows))}

    def told(self):
        return {"on": self.on, "D1": self.first.tolist(), "D2": [v.tolist() for v in self.away], "changed": self.changed, "over": self.over}


class Tap(al.Tap):
    def __init__(self, policy):
        super().__init__(policy)
        self.calls, self.chunks = [], []

    def truth(self):
        """真的历史、当前状态的摘要。"""
        c = self.mid.core
        return digest(*(f[k] for f in c.hist.frames for k in FRAME_KEYS)), digest(*(c.state[k] for k in FRAME_KEYS))

    def predict_action(self, obs, generator=None):
        before = self.truth()
        out = super().predict_action(obs, generator=generator)
        after = self.truth()
        self.calls.append({"step": self.mid.core.step + 1, "hist": before[0], "now": before[1], "hist after": after[0], "now after": after[1]})
        self.chunks.append(out["action"][0].detach().cpu().numpy().copy())
        return out


class Door:
    def __init__(self, scene):
        self.scene, self.sent = scene, []

    def __getattr__(self, name):
        return getattr(self.scene, name)

    def step(self, cmd):
        self.sent.append(np.array(cmd, dtype=np.float64))
        return self.scene.step(cmd)


def place(scene, task, goal):
    """照清单里的一项，用 J 的 Placed 把场景包好；候选方向从这次的表里取。"""
    k, a = task["instr"], task["layout"]
    return al.Placed(scene, ad.loose(k), ad.moved(k, a), [] if a == ad.HERE else wd.angles(k, a, task["episode"]), goal)


def run(scene, kit, task, text, goals, init, fixtures=None, log=None, cls=Walk):
    """→ (可以写进 JSON 的结果, 逐步、逐次采样的数组)。J 那几项照样记，写法、次序不变，moves 是空的；另加 walk（D1、D2、第几步换、第几步起永久不加）、calls（每次叫模型的前后）。"""
    tap, door = Tap(kit.policy), Door(scene)

    def wrap(inner, **kw):
        tap.mid = cls(inner, on=task["way"] == wd.WALK, **al.rows_of(task["instr"], scene.state_spec), **kw)
        return tap.mid
    r = run_basic(door, replace(kit, policy=tap), task, text, goals, init, fixtures, log, wrap)
    full = {**tap.arrays(), **tap.mid.arrays(), "walk_sent": np.stack(door.sent), "walk_chunk": np.stack(tap.chunks)}
    return dict(r, feeds=tap.rows, moves=[], walk=tap.mid.told(), calls=tap.calls), full


if __name__ == "__main__":
    from cerebel.evaluation import walk_synth
    walk_synth.main()
