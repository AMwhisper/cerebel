"""继续时把手感还回去（I）的接线（设计见 docs/gen2/resume_feel.md 第 3 节）：Pausable 的实验用子类，和一层只记东西的策略外壳。runtime/ 和现在的入口、流程都不动，没有别的地方用它。场景由调用方给，本模块不载入 LIBERO。

    r, full = run(scene, kit, task, text, goals, init, fixtures, log)      # 走一条基本指令；A、C、D 用同一个类、开关关着，只有 E 开

GiveBack  只改"继续"以后的第一口：喂给模型的两帧，手（位置、朝向、手指读数）用停以前最后两帧的，物体、设施两份都用现在的
  存  真的开始停、那一刻正在照策略做（where 报 ACT），存下最近两帧真的。停着又说停，不覆盖。停在移位、抬手、停着等的时候不存
  用  单纯的"继续"成功了（真的回到 RUN）才用，只用一次。第二口起两帧都是真的
  扔  换成了别的话、取消、交还、重置
  挪太多就不换  停以前最后一帧和继续那一刻比，直线距离大于 far 米，或者转角大于 turn 度；正好等于的照换
  真的历史、状态、随机流一个数都不改。每次停记一行在 stops 里
Tap       包在策略外面：每次真正交给 predict_action 的五样各记一个摘要；重算的那一次另存完整的五样和整口动作
"""
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.evaluation.feel_design import FAR, HOLD, TURN
from cerebel.evaluation.redirect import digest
from cerebel.evaluation.stopgo import run_basic
from cerebel.obs.libero_goal import build_obs, stack_states, token_obs
from cerebel.runtime.pause import ACT, PAUSED, RUN, Pausable

HAND = ("eef_pos", "eef_quat", "gripper_qpos")
FED = ("objects", "sites", "fixture", "proprio", "instruction")      # 交给模型的五样
frame = lambda f: {k: np.array(v) for k, v in f.items()}


class GiveBack(Pausable):
    on, far, turn = False, FAR, TURN

    def __init__(self, inner, **kw):
        super().__init__(inner, **kw)
        if self.core.obs_transform is not None:
            raise ValueError("中间层另有观测变换：没有核过两样一起用")
        self.kept = self.lend = None                                # 停以前的两帧；下一次采样要喂的两帧
        self.lent, self.stops, self.real = False, [], self.core.policy_obs      # 刚才这次采样换没换；每次停一行；原来取观测的那个函数
        self.core.policy_obs = self.look

    def reset(self, state, seed):
        super().reset(state, seed)
        self.kept, self.lend, self.lent, self.stops = None, None, False, []

    def look(self):
        """这一次采样喂给模型的（未加 batch 维）。"""
        frames, self.lend = self.lend, None
        self.lent = frames is not None
        return self.real() if frames is None else token_obs(build_obs(stack_states(frames)), self.core.instr_vec, self.core.name_emb, self.core.cfg)

    def _pause(self, voided):
        new, phase, frames = self.mode != PAUSED, self.ex.where()["phase"], [frame(f) for f in self.core.hist.frames]
        super()._pause(voided)
        if new:
            self.kept, self.lend = frames if phase == ACT else None, None
            self.stops.append({"step": self.step, "phase": phase, "kept": phase == ACT, "used": False, "why": None if phase == ACT else "停的时候不在照策略做", "mm": None, "deg": None})

    def _drop(self, why):
        """存着的不要了。"""
        if self.kept is not None:
            self.stops[-1]["why"] = why
        self.kept = self.lend = None

    def _unpause(self):
        super()._unpause()
        if self.mode != RUN:                                        # 没继续成：没有活，或者没拿稳、交还了
            if self.ex.where()["phase"] != ACT:
                self._drop("没有继续成")
            return
        kept, self.kept = self.kept, None
        if kept is None:
            return
        now, old, row = frame(self.core.hist.frames[-1]), kept[-1], self.stops[-1]
        far = float(np.linalg.norm(now["eef_pos"] - old["eef_pos"]))
        turn = float(np.degrees((Rotation.from_quat(now["eef_quat"]) * Rotation.from_quat(old["eef_quat"]).inv()).magnitude()))
        row.update(mm=1000 * far, deg=turn)
        if far > self.far or turn > self.turn:
            row["why"] = "挪太多"
        elif not self.on:
            row["why"] = "开关关着"
        else:
            row["used"], self.lend = True, [{**now, **{k: f[k] for k in HAND}} for f in kept]

    def _switch(self, text, voided):
        super()._switch(text, voided)
        if self.mode != PAUSED:                                     # 换不成的仍然停着，手上的活没变：留着
            self._drop("换了话")

    def _cancel(self, voided):
        super()._cancel(voided)
        self._drop("取消了")

    def _look(self, state):
        ev = super()._look(state)
        if self.kept is not None and self.ex.where()["phase"] != ACT:
            self._drop("停着的时候交还了")
        return ev


class Tap:
    """包在策略外面，别的都不变。full(第几步)：要不要另存完整的。"""

    def __init__(self, policy, full=lambda step: False):
        self.policy, self.full, self.mid, self.rows, self.kept = policy, full, None, [], None

    def predict_action(self, obs, generator=None):
        step, fed = self.mid.core.step, {k: v[0].detach().cpu().numpy().copy() for k, v in obs.items()}
        out = self.policy.predict_action(obs, generator=generator)
        self.rows.append({"step": step + 1, "lent": self.mid.lent, **{k: digest(fed[k]) for k in FED}})
        if self.full(step):
            if self.kept is not None:
                raise RuntimeError(f"第 {step} 步之后采样了两次")
            self.kept = {**{f"fed_{k}": v for k, v in fed.items()}, "fed_action": out["action"][0].detach().cpu().numpy().copy()}
        return out


def again_at(task):
    """重算的那一次是在第几步之后采样的：C、E 停满以后，D 当场；A 没有。"""
    return {"A": None, "D": task["t"]}.get(task["arm"], task["t"] + HOLD)


def run(scene, kit, task, text, goals, init, fixtures=None, log=None, cls=GiveBack):
    """→ (可以写进 JSON 的结果, 重算那一次完整的五样和整口 8 × 7)。结果是 run_basic 的，另加 feeds（每次采样喂的五样的摘要）和 stops（每次停一行）。
    task 里有 far 的，挪太多的门槛换成它。"""
    tap = Tap(kit.policy, lambda step: step == again_at(task))

    def wrap(inner, **kw):
        mid = tap.mid = cls(inner, **kw)
        mid.on, mid.far = task["arm"] == "E", task.get("far", FAR)
        return mid
    r = run_basic(scene, replace(kit, policy=tap), task, text, goals, init, fixtures, log, wrap)
    return dict(r, feeds=tap.rows, stops=tap.mid.stops, far=tap.mid.far, turn=tap.mid.turn), tap.kept or {}


if __name__ == "__main__":
    from cerebel.evaluation import feel_synth
    feel_synth.main()
