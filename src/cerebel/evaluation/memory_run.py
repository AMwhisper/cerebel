"""教一次，留得住：一个回合的接线和逐步记录（设计见 docs/gen2/skill_memory.md 第 4 节）。场景由调用方给，本模块不载入 LIBERO。

    run_script(scene, kit, 顺序, seed, init, log)              # 明说脚本：现成的 Cerebel + ScriptedPlanner + run_episode，不导入执行器
    run_memory(scene, kit, 上层文件, 卡片目录, 要说的, seed, init, log)      # 照记忆：执行器 + 只说口令的上层

两条路用同一套参数：谓词连续 10 步算完成，每句最多 300 步，移位打开，停滞只报告，超时就结束，整个回合一条随机流。
逐步记录在 V2.1 的 StepLog 上加（两种顺序都用碗和炉子的 cook_region 作几何）：
  actor [T]  0 策略、1 移位      phase [T]  移位的相（−1 = 不在移位）      instr [T]  这一步在做哪条原子指令（0 放碗、1 开炉子）
  pred_bowl、pred_stove [T]     这一步执行后两条指令各自的完成谓词
前三项是发出这一步动作之前的状态。meta.atoms：下给中间层的原子指令 [[步, 指令, 方式], ...]。
"""
import hashlib
from pathlib import Path

import numpy as np

from cerebel.control import ControlAdapter
from cerebel.envs.libero.steplog import StepLog
from cerebel.evaluation.handoff_design import PHASES
from cerebel.evaluation.memory_design import BOWL, HOLD, MAX_STEPS, ORDER, STOVE
from cerebel.protocols import PolicyAction
from cerebel.runtime import Cerebel, Repositioner, StallDetector, run_episode
from cerebel.upper import ScriptedPlanner


class MemoryLog(StepLog):
    def __init__(self, scene, goals):
        super().__init__(scene, goals[BOWL])
        self.goals = goals

    def before_step(self, status, action, cmd):
        moving = status.repositioning
        self.before(action if action is not None else np.full(7, np.nan, np.float32), cmd)
        self._add(actor=np.int8(moving), phase=np.int8(PHASES.index(status.reposition_phase) if moving else -1),
                  instr=np.int8((BOWL, STOVE).index(status.instruction)))

    def after_step(self, state):
        bowl, stove = (bool(self.scene.check(self.goals[t])) for t in (BOWL, STOVE))
        self.after(state, bowl)
        self._add(pred_bowl=bowl, pred_stove=stove)


def _middle(scene, kit):
    return Cerebel(kit.policy, kit.cfg, kit.encode, lambda t: scene.check(kit.goals[t]), name_emb=kit.name_emb, stall=StallDetector(), max_instr_steps=MAX_STEPS,
                   device=kit.device, start_regions=kit.regions, repositioner=Repositioner(), done_hold=HOLD)


def _drive(loop, scene, kit, planner, mid, task, seed, init, log):
    """两条路共用：reset、记录、控制适配。记录只读，不改动作。"""
    state = scene.reset(init, seed=seed)
    adapter, now = ControlAdapter(kit.action_spec, scene.control_spec), {}

    def adapt(cmd, s):
        now["action"] = np.array(cmd.vec) if isinstance(cmd, PolicyAction) else None      # 策略的原始输出；移位步没有
        return adapter(cmd, s)

    def env_step(cmd):
        if log is not None:
            log.before_step(mid.status(), now["action"], cmd)
        now["state"] = scene.step(cmd)
        return now["state"]

    def on_step(ev, cmds):
        if log is not None:
            log.after_step(now["state"])

    if log is not None:
        log.start(state)
    out = loop(planner, mid, task, state, seed, env_step, adapter=adapt, on_step=on_step, max_total_steps=1000 - scene.settle_steps)
    end = {t: bool(scene.check(kit.goals[t])) for t in (BOWL, STOVE)}
    return {"seed": seed, "steps": out["steps"], "finish": out["finish"], "events": out["events"], "commands": out["commands"], "trace": planner.trace,
            "end_pred": [end[BOWL], end[STOVE]], "start_checks": mid.status().start_checks, "control": adapter.pop_stats()}


def run_script(scene, kit, order, seed, init, log=None):
    mid = _middle(scene, kit)
    r = _drive(run_episode, scene, kit, ScriptedPlanner({order: list(ORDER[order])}), mid, order, seed, init, log)
    return dict(r, atoms=[[c["step"], c["instruction"], c["mode"]] for c in r["commands"] if c["kind"] == "instruct"],
                done=[[e["step"], e["instruction"]] for e in r["events"] if e["kind"] == "done"])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_memory(scene, kit, upper_file, cards_dir, say, seed, init, log=None):
    """记忆只从磁盘读：口令文件和卡片每回合重新读一遍，前后各算一次校验值。"""
    from cerebel.runtime.cards import CardStore
    from cerebel.runtime.skills import SkillMiddle, run_skill_episode
    from cerebel.upper.phrases import PhraseBook, PhrasePlanner
    files = lambda: {"upper": sha(upper_file), **{p.stem: sha(p) for p in sorted(Path(cards_dir).glob("*.json"))}}
    before = files()
    check = lambda t: scene.check(kit.goals[t])
    mid = SkillMiddle(_middle(scene, kit), check, CardStore(cards_dir), kit.goals)
    planner = PhrasePlanner(PhraseBook(upper_file), {"say": [tuple(x) for x in say]}, accept=lambda: check(BOWL) and check(STOVE))
    r = _drive(run_skill_episode, scene, kit, planner, mid, "say", seed, init, log)
    report = r["events"][-1] if r["events"] and r["events"][-1]["kind"] in ("done", "handback", "refused", "ask") and r["events"][-1]["instruction"] not in kit.goals else None
    done = [[e["step"], e["instruction"]] for e in r["events"] if e["kind"] == "done" and e["instruction"] in kit.goals]
    done += [[x["step"], x["which"]] for x in mid.log if x["what"] == "done" and "which" in x]
    return dict(r, atoms=mid.issued, done=done, report=report, log=mid.log, memory=before, memory_same=before == files())
