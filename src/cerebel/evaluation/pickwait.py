"""拿起、停住、等我说放哪儿：一个回合的接线和逐步记录（设计见 docs/gen2/pick_wait.md 第 3、4 节）。场景由调用方给，本模块不载入 LIBERO。

    run_pickwait(scene, kit, task, init, log)                        # 明说：HoldMiddle + WaitPlanner，不经过卡片
    run_pickwait(scene, kit, task, init, log, memory=(口令文件, 卡片目录))      # 照卡片：外面再包 SlotMiddle，记忆只从磁盘读

    run_pickwait(scene, kit, task, init, log, memory, **pickwait_flow.FLOW)     # 现在采用的流程：放完先抬手。新入口用这个；不给就是关着，旧批次照旧能复现

task 是 pickwait_design.tasks 里的一项。两条路用同一个 HoldMiddle、同一套参数：完成谓词连续 10 步，步数上限见 pickwait.LIMITS，移位打开（手里有碗时中间层自己不移），整回合最多 1000 − 落稳的步数。
"""
import json
from dataclasses import asdict

import numpy as np

from cerebel.control import ControlAdapter
from cerebel.envs.libero.steplog import StepLog
from cerebel.evaluation.handoff_design import PHASES
from cerebel.evaluation.memory_run import sha
from cerebel.evaluation.pickwait_design import CARRIERS, CODES, PHRASE, PICK
from cerebel.evaluation.redirect import FRAME_KEYS, digest
from cerebel.evaluation.redirect_design import BOWL, DONE_HOLD, GOAL, NAMES, SOURCES, TEXT
from cerebel.protocols import PolicyAction
from cerebel.runtime import Repositioner, StallDetector
from cerebel.runtime.pickwait import HoldMiddle, SlotMiddle
from cerebel.runtime.skills import run_skill_episode
from cerebel.upper.waiting import WaitPlanner


class Recorded(HoldMiddle):
    """只多记东西，不改动作：发动作之前的状态（now）、每次采样的输入历史和随机流的摘要（samples）、中间层报过的每件事（marks）。codes：在做哪句记成第几号，不在里面的会报错；None = CODES。"""
    codes = None

    def reset(self, state, seed):
        super().reset(state, seed)
        self.samples, self.marks, self.now = [], [], None

    def act(self):
        moving, held = self.hold is None and self.repositioning, self.hold is not None
        fresh = not held and not moving and not self.queue
        self.now = {"stage": self.n, "hold": int(self.hold[2]) if held else 0, "phase": PHASES.index(self.repositioner.phase_name) if moving else -1, "instr": -1 if held else (self.codes or CODES).index(self.text), "sampled": fresh}
        if self.lift_off is not None:
            self.now["lift"] = 0 if self.lifting is None else self.lifting + 1
        if fresh:
            self.samples.append({"step": self.step + 1, "instr": self.now["instr"], "hist": digest(*(f[k] for f in self.hist.frames for k in FRAME_KEYS)), "noise": digest(self.gen.get_state().numpy())})
        return super().act()

    def _mark(self, ev):
        if ev is not None:
            self.marks.append({"step": ev.step, "kind": ev.kind, "text": ev.instruction, "instr_step": ev.instr_step, "info": ev.info})
        return ev

    def observe(self, state):
        return self._mark(super().observe(state))

    def take_report(self):
        return self._mark(super().take_report())


class PickLog(StepLog):
    """V2.1 的逐步记录（几何和 pred 固定是碗和炉子），另加每步：
      stage 第几个动作阶段（0 拿起、1 放、2 开炉子）   hold 0 没停住、+1 合着爪停住、−1 张着爪停住   phase 移位的相（−1 = 不在移位）   instr 在做哪句（CODES 的下标，−1 = 停住）   sampled 这一步采没采样
      count 这一步之后完成谓词连续成立了几步（停住时 0）   pred1、pred5、pred9、pred_stove 四条指令各自的谓词，都直接问场景
      lift  只在"放完先抬手"打开时才有：抬的第几步，0 = 不在抬。抬的那几步 stage 已经是下一件，hold = −1，phase = −1，instr = −1
    前五项和 lift 是发出动作之前的状态。"""

    def __init__(self, scene, stove_goal):
        super().__init__(scene, GOAL[1])
        self.stove_goal = stove_goal

    def before_step(self, now, action, cmd):
        self.before(action if action is not None else np.full(7, np.nan, np.float32), cmd)
        self._add(**{k: np.int8(now[k]) for k in ("stage", "hold", "phase", "instr")}, sampled=bool(now["sampled"]))
        if "lift" in now:
            self._add(lift=np.int8(now["lift"]))

    def after_step(self, state, count):
        p = {k: bool(self.scene.check(GOAL[k])) for k in SOURCES}
        self.after(state, p[1])
        self._add(count=np.int16(count), **{f"pred{k}": v for k, v in p.items()}, pred_stove=bool(self.scene.check(self.stove_goal)))


def told(x):
    """抬手的配置写进记录的样子。后来才有的开关（always）只在打开时写，关着的和以前的记录一样。"""
    return dict({k: v for k, v in asdict(x).items() if k != "always" or v}, after=sorted(x.after), before=sorted(x.before))


def run_pickwait(scene, kit, task, init, log=None, memory=None, lift_off=None):
    """跑一个回合 → 可以写进 JSON 的结果。marks 里的 picked、done、handback 就是停点；步都从 1 数。
    lift_off：放完先抬手的配置（runtime.pickwait.LiftOff），None = 关。打开时结果另带 lifts（每次抬）和 lift_off（用的配置）。"""
    state = scene.reset(init, seed=task["seed"])
    spec, ctl, k = scene.state_spec, scene.control_spec, task["target"]
    inner = Recorded(kit.policy, kit.cfg, kit.encode, lambda t: scene.check(kit.goals[t]), name_emb=kit.name_emb, stall=StallDetector(), device=kit.device, start_regions=kit.regions, repositioner=Repositioner(), done_hold=DONE_HOLD,
                     pick=PICK, carrier=CARRIERS[task["carrier"]], i_obj=spec.objects.index(BOWL), places=TEXT.values(), max_pos=ctl.pos_scale * ctl.limit, max_rot=ctl.rot_scale * ctl.limit, lift_off=lift_off)
    if memory is None:
        mid, planner = inner, WaitPlanner(PICK, [(task["wait"], TEXT[k])], then=task["then"], tail=task["tail"])
    else:
        from cerebel.runtime.cards import CardStore
        from cerebel.upper.phrases import PhraseBook
        files = lambda: {"upper": sha(memory[0]), **{p.stem: sha(p) for p in sorted(memory[1].glob("*.json"))}}
        before = files()
        mid, planner = SlotMiddle(inner, CardStore(memory[1]), kit.goals), WaitPlanner(PhraseBook(memory[0]).lookup(PHRASE), [(task["wait"], NAMES[k])], tail=task["tail"])
    adapter, now = ControlAdapter(kit.action_spec, ctl), {}

    def adapt(cmd, s):
        now["action"] = np.array(cmd.vec) if isinstance(cmd, PolicyAction) else None
        return adapter(cmd, s)

    def env_step(cmd):
        inner.sent(cmd)
        if log is not None:
            log.before_step(inner.now, now["action"], cmd)
        now["state"] = scene.step(cmd)
        return now["state"]

    def on_step(ev, cmds):
        if log is not None:
            log.after_step(now["state"], 0 if inner.now["hold"] else inner.done_count)

    if log is not None:
        log.start(state)
    out = run_skill_episode(planner, mid, PHRASE, state, task["seed"], env_step, adapter=adapt, tick_every=1, on_step=on_step, max_total_steps=1000 - scene.settle_steps)
    res = {"steps": out["steps"], "finish": out["finish"], "events": out["events"], "commands": out["commands"], "trace": planner.trace, "marks": inner.marks, "f": inner.f, "z0": inner.z0, "samples": inner.samples,
           "start_checks": inner.status().start_checks, "control": adapter.pop_stats(), "limit": 1000 - scene.settle_steps, "n_obs_steps": kit.cfg.n_obs_steps, "n_action_steps": kit.cfg.n_action_steps, "carrier_text": inner.carrier}
    if lift_off is not None:
        res.update(lifts=inner.lifts, lift_off=told(lift_off))
    if memory is not None:
        res.update(card_log=mid.log, issued=mid.issued, memory=before, memory_same=before == files())
    return json.loads(json.dumps(res, ensure_ascii=False, default=lambda v: v.item()))


if __name__ == "__main__":
    from cerebel.evaluation import pickwait_synth
    pickwait_synth.main()
