"""小闭环"放碗后换指令"的运行接线（设计见 docs/gen2/handoff.md）：两条链、三支，直接用现有的 run_episode、Cerebel、Repositioner。

    out = run_chain(scene, kit, "S", "b", seed, init, log=ChainLog(scene, goal1))      # 一个回合

三支只差第一段什么时候算完成，都写成"每一步一个条件 + 连续几步"，连续几步由中间层自己的 done_hold 数：
  p10  谓词，10 步（现行）     p20  谓词，20 步     b  规则乙的 C(j)，HOLD_STEPS 步（confirm_online.RuleBOnline）
第二段一律谓词连续 SECOND_HOLD = 10 步。done_hold 是整个中间层共用的一个属性，所以换段时由 StageMiddle 改回 10。

StageMiddle 只在 Cerebel 外面加三件事，不改它的任何判断：
  换到第二段   先由 Cerebel 清空动作队列、消抖计数清零、决定要不要移位；然后 done_hold 改成 10，策略的随机流重设为
               回合种子 + SEED2（噪声诊断 + SEED2_NOISE）。两件事都在下一次采样之前，三支相同
  act 之前     记下发出这一步动作之前的状态：属于哪一段、是不是移位在动、移位在哪一相（issued）
规则乙的输入在 env_step 里取：State 的碗和目标标记点位置、交给 scene.step 的那个命令的最后一维（与 StepLog 的 action_cmd[:, -1] 是同一个量），
从回合第 1 步起每步推一次，只在第一段推。第一段里规则乙这一支不查谓词（逐步记录器另外查，只写进记录）。

本模块不载入 LIBERO：场景由调用方给，只用 reset / step / check 和规格。
"""
import json
from dataclasses import dataclass

import numpy as np

from cerebel.control import ControlAdapter
from cerebel.envs.libero.steplog import StepLog
from cerebel.evaluation.confirm_online import RuleBOnline
from cerebel.evaluation.handoff_design import CHAINS, HOLDS, PHASES, POLICY, REPOSITION, SECOND_HOLD, SEED2
from cerebel.protocols import PolicyAction
from cerebel.runtime import MAX_INSTR_STEPS, Cerebel, Repositioner, StallDetector, run_episode
from cerebel.upper import ScriptedPlanner


@dataclass
class Kit:
    """一个进程里各回合共用的东西：策略、指令向量、完成谓词、起始区域。"""
    policy: object
    cfg: object
    encode: object                                                  # 指令文本 → 指令向量
    name_emb: object
    goals: dict                                                     # 指令文本 → 完成谓词
    regions: dict                                                   # 指令文本 → 起始区域
    action_spec: object                                             # 策略的动作空间
    device: object = "cpu"


class StageMiddle(Cerebel):
    """分两段的中间层（见模块开头）。"""

    def __init__(self, *args, first_hold, seed2_offset=SEED2, **kw):
        super().__init__(*args, done_hold=first_hold, **kw)
        self.first_hold, self.seed2_offset = first_hold, seed2_offset

    def reset(self, state, seed):
        super().reset(state, seed)
        self.stage, self.seed, self.done_hold = -1, seed, self.first_hold
        self.holds, self.seeds = [], []                             # 每一段实际用的 done_hold 和随机种子（记录用）
        self.issued = None

    def set_instruction(self, text, mode="new"):
        if mode != "new" or self.stage >= 1:
            raise RuntimeError("小闭环只有两段，每段只下达一次，不重下")
        super().set_instruction(text, mode)                         # 清空动作队列、消抖计数清零、按需开始移位
        self.stage += 1
        if self.stage == 1:                                         # 换到第二段：队列已经清空，还没有采样
            self.done_hold = SECOND_HOLD
            self.gen.manual_seed(self.seed + self.seed2_offset)
        self.holds.append(self.done_hold)
        self.seeds.append(self.seed + (self.seed2_offset if self.stage == 1 else 0))

    def act(self):
        s = self.status()                                           # 发出动作之前的状态
        self.issued = {"segment": self.stage, "actor": REPOSITION if s.repositioning else POLICY,
                       "phase": PHASES.index(s.reposition_phase) if s.repositioning else -1}
        cmd = super().act()
        self.issued["action"] = np.array(cmd.vec) if isinstance(cmd, PolicyAction) else None
        return cmd


# ======================================================================
# 逐步记录
# ======================================================================
def policy_row(issued, dim=7):
    """action_policy 的一行；移位步没有策略动作，记 NaN（缺失），不填 0。"""
    return issued["action"] if issued["action"] is not None else np.full(dim, np.nan, np.float32)


class ChainLog(StepLog):
    """V2.1 的逐步记录（物体和目标取第一段的），从头记到整条链结束，另加每步四项：
      segment [T]  属于第几段（0 / 1）    actor [T]  谁在动（POLICY / REPOSITION）    phase [T]  移位在哪一相（PHASES 的下标，−1 = 不在移位）
      pred2 [T]    这一步执行后第二段的谓词（pred 是第一段的）
    前三项都是发出这一步动作之前的状态。"""

    def before_step(self, issued, cmd):
        self.before(policy_row(issued), cmd)
        self._add(**{k: np.int8(issued[k]) for k in ("segment", "actor", "phase")})

    def after_step(self, state, check1, check2):
        self.after(state, check1())
        self._add(pred2=bool(check2()))


class PlainLog:
    """记录器关着时用：只留 State 和命令，不查谓词，不读仿真。用来核对开关记录器不改变轨迹。"""

    def start(self, state):
        self.rows = {}
        self._state(state)

    def _add(self, **kw):
        for k, v in kw.items():
            self.rows.setdefault(k, []).append(v)

    def _state(self, state):
        self._add(**{f"state_{k}": np.array(v) for k, v in state.items()})

    def before_step(self, issued, cmd):
        self._add(action_policy=np.array(policy_row(issued)), action_cmd=np.array(cmd, dtype=np.float64),
                  **{k: np.int8(issued[k]) for k in ("segment", "actor", "phase")})

    def after_step(self, state, check1, check2):
        self._state(state)

    def arrays(self, meta):
        return {**{k: np.array(v) for k, v in self.rows.items()}, "meta": np.array(json.dumps(meta, ensure_ascii=False))}


# ======================================================================
# 一个回合
# ======================================================================
def run_chain(scene, kit, chain, arm, seed, init, fixtures=None, second=True, seed2_offset=SEED2, log=None,
              max_instr_steps=MAX_INSTR_STEPS, stall=None):
    """跑一个回合，返回可以写进 JSON 的结果。second=False：第一段报完成就结束（核对批）。

    r / r2：第一段 / 第二段报完成的步（回合总步数，从 1 数），没报为 None。第 max_instr_steps 步恰好报完成的算完成（done 优先于 timeout）。
    success：结束那一步两段的谓词同时为真。strict：另外还要第二段报了完成。second=False 时都是 None。
    """
    t1, t2 = CHAINS[chain]
    goal1, goal2 = kit.goals[t1], kit.goals[t2]
    state = scene.reset(init, seed=seed, fixtures=fixtures)
    spec = scene.state_spec
    i_obj, i_site = spec.objects.index(goal1[0][1]), spec.sites.index(goal1[0][2])
    rule = RuleBOnline(goal1[0][2], state["obj_pos"][i_obj], state["site_pos"][i_site]) if arm == "b" else None

    def is_done(text):                                              # 中间层每一步问一次；连续几步由它的 done_hold 数
        if text == t1 and rule is not None:
            return rule.ok
        return scene.check(kit.goals[text])

    mid = StageMiddle(kit.policy, kit.cfg, kit.encode, is_done, name_emb=kit.name_emb, stall=stall or StallDetector(),
                      max_instr_steps=max_instr_steps, device=kit.device, start_regions=kit.regions, repositioner=Repositioner(),
                      first_hold=HOLDS[arm], seed2_offset=seed2_offset)
    planner = ScriptedPlanner({chain: [t1, t2] if second else [t1]})      # 停滞只报告；超时就结束，不重下；不查前置条件
    adapter = ControlAdapter(kit.action_spec, scene.control_spec)
    now = {}

    def env_step(cmd):
        if log is not None:
            log.before_step(mid.issued, cmd)
        now["state"] = s = scene.step(cmd)
        if rule is not None and mid.stage == 0:                     # 规则乙：本步实际下发的命令，执行后的 State
            rule.push(s["obj_pos"][i_obj], s["site_pos"][i_site], cmd[-1])
        return s

    def on_step(ev, cmds):
        if log is not None:
            log.after_step(now["state"], lambda: scene.check(goal1), lambda: scene.check(goal2))

    if log is not None:
        log.start(state)
    out = run_episode(planner, mid, chain, state, seed, env_step, adapter=adapter, on_step=on_step,
                      max_total_steps=1000 - scene.settle_steps)
    done = {e["instruction"]: e["step"] for e in out["events"] if e["kind"] == "done"}
    end = [bool(scene.check(goal1)), bool(scene.check(goal2))] if second else [None, None]
    r, r2 = done.get(t1), done.get(t2)
    return {"chain": chain, "arm": arm, "seed": seed, "second": second, "r": r, "r2": r2, "steps": out["steps"], "finish": out["finish"],
            "success": all(end) if second else None, "strict": bool(all(end) and r2 is not None) if second else None, "end_pred": end,
            "stage_end": mid.stage, "holds": mid.holds, "seeds": mid.seeds, "start_checks": mid.status().start_checks,
            "events": out["events"], "commands": out["commands"], "trace": planner.trace, "control": adapter.pop_stats()}


if __name__ == "__main__":
    from cerebel.evaluation import handoff_synth
    handoff_synth.main(["--n", "200"])
