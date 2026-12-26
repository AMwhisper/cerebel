"""随时停、随时续 · 主实验的接线和逐步记录（设计见 docs/gen2/pause.md 第 3、5 节）。场景由调用方给，本模块不载入 LIBERO。

    out = run_pause(scene, kit, 清单里的一项, 指令文字, 11 条的谓词, 起点, 设施位姿, log=PauseLog(scene))

PauseMiddle 只在 Cerebel 外面加这些，不改它的任何判断；不给移位器，也不给起始区域：
  停   第 t 个任务步做完就停，锁住这一刻实测的位姿，80 个环境步。命令同「拿起、停住」的停住：每步朝锁住的位姿纠正，最多 5 厘米、0.5 弧度；夹爪命令恰好是 0，内部目标不变
       停的时候只更新状态和观测历史：不采样、不取随机数、不判谓词、不占任务步。停末读一次谓词，只记下来
  续   不重新下达指令，任务步、完成计数、随机流都接着用。B 先做完队列里剩下的动作；C 在 t 清空队列，续做的第一步用当时的状态采样；D 不停，在 t 清空队列
首次成立那一刻由入口查 11 条谓词，把主结果定死；同一个策略、同一条随机流接着跑到连续 10 步成立，或者满 300 个任务步。
"""
import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.control import ControlAdapter
from cerebel.envs.libero.steplog import StepLog
from cerebel.evaluation.cap import LightArm
from cerebel.evaluation.pause_design import ARMS, DONE_HOLD, FRESH, HOLD, MAX_TASK, PAUSED
from cerebel.evaluation.redirect import FRAME_KEYS, OneCommand, digest, limited
from cerebel.evaluation.redirect_design import GOAL
from cerebel.protocols import EefDelta, Event, PolicyAction
from cerebel.runtime import Cerebel, StallDetector, run_episode


class PauseMiddle(Cerebel):
    def __init__(self, *args, arm, t, max_pos, max_rot, **kw):
        super().__init__(*args, done_hold=DONE_HOLD, max_instr_steps=MAX_TASK, start_regions=None, repositioner=None, **kw)
        if arm not in ARMS or (t is None) != (arm == "A"):
            raise ValueError(f"支 {arm}，停点 {t}")
        self.arm, self.t, self.max_pos, self.max_rot = arm, t, max_pos, max_rot

    def reset(self, state, seed):
        super().reset(state, seed)
        self.waiting, self.held = False, 0                          # 正在停；已经停了几步
        self.first = self.end_pred = self.left = None               # 首次成立的任务步；停末的谓词；第 t 步做完还剩几个动作
        self.samples, self.now = [], None

    def act(self):
        fresh = not self.waiting and not self.queue
        self.now = {"held": self.held + 1 if self.waiting else 0, "sampled": fresh}
        if self.waiting:
            p, q = self.state["eef_pos"], self.state["eef_quat"]
            turn = (Rotation.from_quat(self.q0) * Rotation.from_quat(q).inv()).as_rotvec()
            return EefDelta(dpos=limited(self.p0 - p, self.max_pos), drot=limited(turn, self.max_rot), gripper=0.0)
        if fresh:                                                   # 采样之前：输入历史和随机流的摘要
            self.samples.append({"step": self.step + 1, "task": self.instr_step + 1, "hist": digest(*(f[k] for f in self.hist.frames for k in FRAME_KEYS)), "noise": digest(self.gen.get_state().numpy())})
        return super().act()

    def observe(self, state):
        if self.waiting:                                            # 停着：只更新状态和历史
            self.hist.push(state)
            self.state = state
            self.step, self.held = self.step + 1, self.held + 1
            if self.held == HOLD:
                self.waiting, self.end_pred = False, bool(self.is_done(self.instruction))      # 停末只读一次，不进任何计数
            return None
        ev = super().observe(state)
        if self.done_count and self.first is None:
            self.first = self.instr_step
        if ev is not None and ev.kind in ("done", "timeout"):       # done = 连续 10 步成立
            return Event("stop", self.instruction, self.step, self.instr_step, 0, {"why": ev.kind})
        if self.instr_step == self.t:
            if self.first is not None:
                raise RuntimeError(f"第 {self.t} 步要停，可是第 {self.first} 步已经成立过：停点或前缀不对")
            self._cut(state)
        return None

    def _cut(self, state):
        self.left = len(self.queue)
        if self.arm in FRESH:
            self.queue.clear()
        if self.arm in PAUSED:
            self.waiting, self.p0, self.q0 = True, state["eef_pos"].copy(), state["eef_quat"].copy()


class PauseLog(StepLog):
    """V2.1 的逐步记录（几何、接触和 pred 固定是碗和炉子，不是当前指令的），加上轻的手臂记录（cap_ 开头），另加每个环境步：
      held [T]      停的第几步，0 = 不在停
      task [T]      做完这一步时的任务步数，停的时候不变
      own [T]       自己那条指令的谓词：0、1；−1 = 停着，没有读
      count [T]     自己的谓词连续成立了几步
      sampled [T]   这一步有没有采样
    停着的步 pred 也没有读，记假。夹爪的内部目标是 gripper_action（这一步之后）。"""

    def __init__(self, scene):
        super().__init__(scene, GOAL[1])

    def start(self, state):
        super().start(state)
        self.arm = LightArm(self.scene.physics)                     # 仿真是 reset 时新建的，落稳以后才挂上
        self.arm.attach()

    def before_step(self, now, action, cmd):
        self.before(action if action is not None else np.full(7, np.nan, np.float32), cmd)
        self._add(held=np.int16(now["held"]), sampled=bool(now["sampled"]))

    def after_step(self, state, now, task, count):
        paused = now["held"] > 0
        self.after(state, not paused and self.scene.check(self.goal))
        self._add(task=np.int16(task), own=np.int8(-1 if paused else count > 0), count=np.int16(count))

    def arrays(self, meta):
        return {**super().arrays(meta), **self.arm.finish()}


def run_pause(scene, kit, task, text, goals, init, fixtures=None, log=None, middle=PauseMiddle):
    """跑一个回合 → 可以写进 JSON 的结果。goals：11 条指令的谓词，按编号。
    first 首次成立的任务步（没有为 None）；success 主口径；ten 副口径（连续 10 步）；achieved、unavailable 在首次成立那一刻取，没成立就在结束时取，算法同 eval_libero。"""
    k, state = task["instr"], scene.reset(init, seed=task["seed"], fixtures=fixtures)
    ctl, seen, now = scene.control_spec, {}, {}
    before = [scene.try_check(g) for g in goals]
    mid = middle(kit.policy, kit.cfg, kit.encode, lambda s: scene.check(kit.goals[s]), name_emb=kit.name_emb, stall=StallDetector(), device=kit.device,
                      arm=task["arm"], t=task["t"], max_pos=ctl.pos_scale * ctl.limit, max_rot=ctl.rot_scale * ctl.limit)
    planner, adapter = OneCommand(text), ControlAdapter(kit.action_spec, ctl)

    def look():
        after = [scene.try_check(g) for g in goals]
        seen.update(achieved=[j for j, (a, b) in enumerate(zip(before, after)) if a is False and b is True], unavailable=[j for j, (a, b) in enumerate(zip(before, after)) if a is None or b is None])

    def adapt(cmd, s):
        now["action"] = np.array(cmd.vec) if isinstance(cmd, PolicyAction) else None
        return adapter(cmd, s)

    def env_step(cmd):
        if log is not None:
            log.before_step(mid.now, now["action"], cmd)
        now["state"] = scene.step(cmd)
        return now["state"]

    def on_step(ev, cmds):
        if mid.first is not None and not seen:
            look()
        if log is not None:
            log.after_step(now["state"], mid.now, mid.instr_step, mid.done_count)

    if log is not None:
        log.start(state)
    out = run_episode(planner, mid, "pause", state, task["seed"], env_step, adapter=adapt, on_step=on_step, max_total_steps=1000 - scene.settle_steps)
    if not seen:                                                    # 到结束都没成立过
        look()
    return {"arm": task["arm"], "instr": k, "seed": task["seed"], "t": task["t"], "text": text, "goal_own": goals[k], "first": mid.first, "success": mid.first is not None, "ten": out["finish"] == "done", "steps": out["steps"], "task_steps": mid.instr_step,
            "finish": out["finish"], "end_pred": mid.end_pred, "left": mid.left, **seen, "goal_true_at_start": bool(before[k]), "samples": mid.samples, "control": adapter.pop_stats(), "n_obs_steps": kit.cfg.n_obs_steps, "n_action_steps": kit.cfg.n_action_steps}


if __name__ == "__main__":
    from cerebel.evaluation import pause_synth
    pause_synth.main()
