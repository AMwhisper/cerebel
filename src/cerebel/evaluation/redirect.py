"""提起碗后换去向：触发、手写保持、换句的接线和逐步记录（设计见 docs/gen2/redirect.md 第 2、3 节）。场景由调用方给，本模块不载入 LIBERO。

    out = run_redirect(scene, kit, 来源, 分支, seed, init, log=RedirectLog(scene))

RedirectMiddle 只在 Cerebel 外面加这些，不改它的任何判断；自动移位全部关闭（不给移位器，也不给起始区域）：
  触发   第一句里首个同时满足"这一步实际发出的夹爪命令 > 0"和"碗心比落稳后的起点高出 0.03 米以上"的步 f。同一步原句已连续 10 步成立，算完成，不分叉
  O      动作队列、观测历史、完成计数、随机流都保留；步数上限改成 f + 240
  I      f 那一步就清空队列、按 new 下达第二句、计数清零、随机流重设为回合种子 + 1,000,000；上限 240 步
  H      f 之后先手写保持 20 步：每步更新状态和历史，不调用策略、不取噪声、不攒完成步数；满了再按 I 的办法下达第二句
  hold   保持 200 步就结束（B1）
  old    不分叉，第一句从头限 300 步
  报完成（第 r 步）之后，同一条指令照常再走 20 步（保留队列和随机流），给放稳用
手写保持：记下 s_f 的末端位置 p₀、朝向 R₀，每步用最新实测的 p、R，在世界系里发 p₀ − p 和 log(R₀Rᵀ)，各按模长限到控制规格的单步量程，夹爪 +1，走原来的适配器。
  State 的朝向是手部刚体的，控制器跟踪的是 TCP，两者差一个固定的右乘旋转，在 R₀Rᵀ 里抵消。
  控制器的一个性质：转动命令恰好全 0 时，它沿用上一次的朝向目标（robosuite osc.py）。保持的第一步 R 就是 R₀，可能碰上；逐步记录里有 goal_ori，照实可查。
"""
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.control import ControlAdapter
from cerebel.envs.libero.steplog import StepLog
from cerebel.evaluation.redirect_design import (AFTER, BOWL, BUDGET, DONE_HOLD, FIRST, FIRST_MAX, GOAL, HOLD, LIFT, LONG, SECOND, SEED2, SOURCES, TEXT, WAIT, target)
from cerebel.protocols import CONTINUE, Command, EefDelta, Event, PolicyAction
from cerebel.runtime import Cerebel, StallDetector, run_episode

FRAME_KEYS = ("eef_pos", "eef_quat", "fixture_qpos", "gripper_qpos", "obj_pos", "obj_quat", "site_pos")      # 观测历史的摘要按这个顺序


def digest(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else np.ascontiguousarray(p).tobytes())
    return h.hexdigest()[:16]


def limited(v, most):
    n = np.linalg.norm(v)
    return v if n <= most else v * most / n


class RedirectMiddle(Cerebel):
    def __init__(self, *args, source, branch, cut, i_bowl, max_pos, max_rot, **kw):
        super().__init__(*args, done_hold=DONE_HOLD, max_instr_steps=FIRST_MAX, start_regions=None, repositioner=None, **kw)
        self.source, self.branch, self.cut, self.i_bowl, self.max_pos, self.max_rot = source, branch, cut, i_bowl, max_pos, max_rot
        self.wait = {"H": WAIT, "h": LONG}.get(branch[0], 0)        # "hold" 保持 200 步

    def reset(self, state, seed):
        super().reset(state, seed)
        self.max_instr_steps = FIRST_MAX
        self.seed, self.z0, self.stage = seed, float(state["obj_pos"][self.i_bowl][2]), FIRST
        self.f = self.r = self.second = self.dropped = self.count_f = self.why = None
        self.waited, self.count, self.samples, self.log = 0, 0, [], []
        self.now, self.cmd = None, None

    # ---------------- 发动作 ----------------
    def act(self):
        idx = -1 if self.stage == HOLD else [TEXT[k] for k in SOURCES].index(self.instruction)
        fresh = self.stage != HOLD and not self.queue
        self.now = {"stage": self.stage, "instr": idx, "sampled": fresh}
        if self.stage == HOLD:
            p, q = self.state["eef_pos"], self.state["eef_quat"]
            turn = (Rotation.from_quat(self.q0) * Rotation.from_quat(q).inv()).as_rotvec()
            return EefDelta(dpos=limited(self.p0 - p, self.max_pos), drot=limited(turn, self.max_rot), gripper=1.0)
        if fresh:                                                   # 这一步要采样：记下输入历史和随机流的摘要
            self.samples.append({"step": self.step + 1, "instr": idx, "hist": digest(*(f[k] for f in self.hist.frames for k in FRAME_KEYS)), "noise": digest(self.gen.get_state().numpy())})
        return super().act()

    def sent(self, cmd):
        """这一步实际发给环境的命令（适配之后）。"""
        self.cmd = np.array(cmd, dtype=np.float64)

    # ---------------- 看结果 ----------------
    def observe(self, state):
        if self.stage == HOLD:                                      # 等待：只更新状态和历史
            self.hist.push(state)
            self.state = state
            self.step += 1
            self.waited, self.count = self.waited + 1, 0
            if self.waited < self.wait:
                return None
            return self._stop("hold_end") if self.branch == "hold" else self._say()
        ev = super().observe(state)
        self.count = self.done_count
        if ev is not None and self.r is None:
            self.log.append({"step": self.step, "what": ev.kind, "instr_step": ev.instr_step})
        done, settling = ev is not None and ev.kind == "done" and self.r is None, self.r is not None
        if done:
            self.r = self.step
        if self.stage == SECOND and self.cut is not None and self.step - (self.f if self.second is None else self.second) == self.cut:
            return self._stop("cut")
        if settling:                                                # 报完成之后的放稳窗口
            return self._stop("complete") if self.step == self.r + AFTER else None
        if done:
            return None
        if self.stage == FIRST and self.branch != "old" and self.step <= FIRST_MAX and self.cmd[-1] > 0 and float(state["obj_pos"][self.i_bowl][2]) - self.z0 > LIFT:
            return self._fork(state)
        return self._stop("timeout") if ev is not None and ev.kind == "timeout" else None

    def _fork(self, state):
        self.f, self.dropped, self.count_f = self.step, len(self.queue), self.done_count
        if self.branch == "O":
            self.stage, self.max_instr_steps = SECOND, self.instr_step + BUDGET
            return None
        if self.wait:
            self.stage, self.p0, self.q0 = HOLD, state["eef_pos"].copy(), state["eef_quat"].copy()
            self.queue.clear()
            return None
        return self._say()

    def _say(self):
        """下达第二句：清空队列、计数清零（Cerebel 自己做），随机流重设，上限换成 240 步。观测历史保留。"""
        self.max_instr_steps = BUDGET
        self.set_instruction(TEXT[target(self.source, self.branch)], "new")
        self.gen.manual_seed(self.seed + SEED2)
        self.stage, self.second = SECOND, self.step
        return None

    def _stop(self, why):
        self.why = why
        return Event("stop", self.instruction, self.step, self.instr_step, 0, {"why": why})


class OneCommand:
    """上层：只下达第一句；中间层说停就停。第二句由实验自己的子类下达。"""

    def __init__(self, text):
        self.text, self.trace = text, []

    def start(self, task):
        return Command("instruct", self.text)

    def on_event(self, ev):
        return Command("finish", reason=ev.info["why"]) if ev.kind == "stop" else CONTINUE

    def on_tick(self, step):
        return CONTINUE


class RedirectLog(StepLog):
    """V2.1 的逐步记录（几何和 pred 固定是碗和炉子，不是当前指令的标签），另加每步：
      stage 0 第一句、1 保持、2 第二句    instr 当前指令在 SOURCES 里的下标（−1 = 保持中）    sampled 这一步采没采样    前三项是发出动作之前的状态
      count 这一步之后完成谓词连续成立了几步（换句清零之前的值）    pred1、pred5、pred9 三条指令各自的 On 谓词，都直接问场景"""

    def __init__(self, scene):
        super().__init__(scene, GOAL[1])

    def before_step(self, now, action, cmd):
        self.before(action if action is not None else np.full(7, np.nan, np.float32), cmd)
        self._add(stage=np.int8(now["stage"]), instr=np.int8(now["instr"]), sampled=bool(now["sampled"]))

    def after_step(self, state, count):
        p = {k: bool(self.scene.check(GOAL[k])) for k in SOURCES}
        self.after(state, p[1])
        self._add(count=np.int16(count), **{f"pred{k}": v for k, v in p.items()})


class BareLog:
    """附加记录关掉时用：只留 State 和命令，不查谓词、不读仿真。"""

    def start(self, state):
        self.rows = {}
        self._put(**{f"state_{k}": np.array(v) for k, v in state.items()})

    def _put(self, **kw):
        for k, v in kw.items():
            self.rows.setdefault(k, []).append(v)

    def before_step(self, now, action, cmd):
        self._put(action_policy=action if action is not None else np.full(7, np.nan, np.float32), action_cmd=np.array(cmd, dtype=np.float64), stage=np.int8(now["stage"]), instr=np.int8(now["instr"]),
                  sampled=bool(now["sampled"]))

    def after_step(self, state, count):
        self._put(count=np.int16(count), **{f"state_{k}": np.array(v) for k, v in state.items()})

    def arrays(self, meta):
        return {**{k: np.array(v) for k, v in self.rows.items()}, "meta": np.array(json.dumps(meta, ensure_ascii=False))}


def run_redirect(scene, kit, source, branch, seed, init, cut=None, log=None):
    """跑一个回合 → 可以写进 JSON 的结果。f 触发步、r 本支报完成的步、second 第二句下达的步（都从 1 数，没有为 None）；end 停下的原因。"""
    state = scene.reset(init, seed=seed)
    spec, ctl = scene.state_spec, scene.control_spec
    mid = RedirectMiddle(kit.policy, kit.cfg, kit.encode, lambda t: scene.check(kit.goals[t]), name_emb=kit.name_emb, stall=StallDetector(), device=kit.device,
                         source=source, branch=branch, cut=cut, i_bowl=spec.objects.index(BOWL), max_pos=ctl.pos_scale * ctl.limit, max_rot=ctl.rot_scale * ctl.limit)
    planner, adapter, now = OneCommand(TEXT[source]), ControlAdapter(kit.action_spec, ctl), {}

    def adapt(cmd, s):
        now["action"] = np.array(cmd.vec) if isinstance(cmd, PolicyAction) else None
        return adapter(cmd, s)

    def env_step(cmd):
        mid.sent(cmd)
        if log is not None:
            log.before_step(mid.now, now["action"], cmd)
        now["state"] = scene.step(cmd)
        return now["state"]

    def on_step(ev, cmds):
        if log is not None:
            log.after_step(now["state"], mid.count)

    if log is not None:
        log.start(state)
    out = run_episode(planner, mid, "redirect", state, seed, env_step, adapter=adapt, on_step=on_step, max_total_steps=1000 - scene.settle_steps)
    return {"source": source, "branch": branch, "seed": seed, "cut": cut, "steps": out["steps"], "end": out["finish"], "f": mid.f, "r": mid.r, "second": mid.second, "dropped": mid.dropped, "count_f": mid.count_f,
            "z0": mid.z0, "samples": mid.samples, "events": mid.log, "start_checks": mid.status().start_checks, "control": adapter.pop_stats(),
            "n_obs_steps": kit.cfg.n_obs_steps, "n_action_steps": kit.cfg.n_action_steps, "targets": {str(k): GOAL[k] for k in SOURCES}, "texts": {str(k): TEXT[k] for k in SOURCES}}


if __name__ == "__main__":
    from cerebel.evaluation import redirect_synth
    redirect_synth.main()
