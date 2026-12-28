"""接回去（M）的接线：顺着停（L）的实验用子类，和一层只记东西的策略外壳（设计见 docs/gen2/rejoin.md 第 3 节和登记）。runtime/、F、I、J、K、L 的文件和现在的入口、流程都不动，没有别的地方用它。场景由调用方给，本模块不载入 LIBERO。

    r, full = run(scene, kit, task, text, goals, init, fixtures, log)      # 同 coast.run_one，结果另加 feeds（每次采样一行）；full 是换的那一次喂的完整五样和模型给的整口动作，没有换过就是空的

Rejoin     停法照 L 的顺着停，一样不改。只多一件事：继续以后第一次采样，喂给模型的两帧换成停点那两帧，整帧都换（手、手指、物体、标记点、设施）
  存   喊停那一刻，真的历史里最近两帧的拷贝，也就是第 t − 1、t 步做完的状态。停着又说停，不覆盖
  用   真的继续了以后，只用一次，用完就扔。第二次采样起喂的都是真的
  真的历史、当前状态、随机流、任务步数，一个都不改。不设"挪太多就不换"
  swap = False 只关"换第一口"，顺着滑照旧开着，就是 L 的 CoastPause，逐位相同；只在实验里核对用，不是产品开关
喂旧的整帧，停的时候东西动过就看不到：所以这只是仿真里的诊断，不是能在线用的做法
Tap        包在策略外面，别的都不变：每次真正交给 predict_action 的五样各记一个摘要，换没换；叫模型以前、以后，真的历史和当前状态各记一个摘要，当场就看得出有没有被改写
"""
from dataclasses import replace

from cerebel.evaluation import coast as co
from cerebel.evaluation.feel import FED, frame
from cerebel.evaluation.redirect import FRAME_KEYS, digest
from cerebel.obs.libero_goal import build_obs, stack_states, token_obs
from cerebel.runtime.pause import PAUSED


class Rejoin(co.CoastPause):
    swap = True

    def __init__(self, inner, **kw):
        super().__init__(inner, **kw)
        if self.core.obs_transform is not None:
            raise ValueError("中间层另有观测变换：没有核过两样一起用")
        self.kept = self.lend = None                                # 停点那两帧；下一次采样要喂的两帧
        self.lent, self.real = False, self.core.policy_obs          # 刚才这次采样换没换；原来取观测的那个函数
        self.core.policy_obs = self.look

    def reset(self, state, seed):
        super().reset(state, seed)
        self.kept, self.lend, self.lent = None, None, False

    def _pause(self, voided):
        if self.mode != PAUSED:
            self.kept = [frame(f) for f in self.core.hist.frames]
        super()._pause(voided)

    def _go(self, doing, switched, voided):
        super()._go(doing, switched, voided)
        self.lend, self.kept = self.kept if self.swap else None, None

    def look(self):
        """这一次采样喂给模型的（未加 batch 维）。"""
        frames, self.lend = self.lend, None
        self.lent = frames is not None
        return self.real() if frames is None else token_obs(build_obs(stack_states(frames)), self.core.instr_vec, self.core.name_emb, self.core.cfg)


class RejoinOff(Rejoin):
    swap = False


class Tap:
    def __init__(self, policy):
        self.policy, self.mid, self.rows, self.kept = policy, None, [], None

    def truth(self):
        """真的历史、当前状态的摘要。"""
        c = self.mid.core
        return digest(*(f[k] for f in c.hist.frames for k in FRAME_KEYS)), digest(*(c.state[k] for k in FRAME_KEYS))

    def predict_action(self, obs, generator=None):
        fed, (hist, now) = {k: v[0].detach().cpu().numpy().copy() for k, v in obs.items()}, self.truth()
        out = self.policy.predict_action(obs, generator=generator)
        after = self.truth()
        self.rows.append({"step": self.mid.core.step + 1, "lent": self.mid.lent, **{k: digest(fed[k]) for k in FED}, "hist": hist, "now": now, "hist after": after[0], "now after": after[1]})
        if self.mid.lent and self.kept is None:
            self.kept = {**{f"fed_{k}": v for k, v in fed.items()}, "fed_action": out["action"][0].detach().cpu().numpy().copy()}
        return out


def run(scene, kit, task, text, goals, init, fixtures=None, log=None, cls=Rejoin):
    """→ (可以写进 JSON 的结果, 换的那一次完整的五样和整口动作)。"""
    tap = Tap(kit.policy)

    def make(*a, **kw):
        tap.mid = cls(*a, **kw)
        return tap.mid
    r = co.run_one(scene, replace(kit, policy=tap), task, text, goals, init, fixtures, log, make)
    return dict(r, feeds=tap.rows), tap.kept or {}


if __name__ == "__main__":
    from cerebel.evaluation import rejoin_synth
    rejoin_synth.main()
