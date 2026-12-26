"""放完先抬手，再移位：中间层的子类、一个回合的接线、逐步记录，和离线算手指离碗沿多高（设计见 docs/gen2/retreat.md 第 3、7 节）。场景由调用方给，本模块导入时不载入 LIBERO。

    out = run_retreat(scene, kit, task, init, log)                   # task 是 retreat_design.tasks 里的一项，way = as_is / retreat / wait

RetreatMiddle 只在"停满了、下一句要移位"的时候多做一件事，别的都是 C 的 HoldMiddle：
  s 那一刻      父类照旧按 s 的状态查一次起始区域。不用移位的，什么都不插
  要移位的      父类这时已经用 s 的位姿启动了移位器，作废。改成"停住"：参照位姿 = s 时实测的位置和朝向，高度加 6 厘米（多等加 0），爪张着，走 20 步。
                用的就是停住那套命令，目标只记这一次。第一步转动恰好是 0，控制器沿用旧的朝向目标，照旧
  第 20 步结束  净升高 = 此刻实测的手心高度 − s 时的。退开那一支不到 5 厘米：当步停住，爪张着，交还（why = not_clear），不移位
                否则用此刻实测的位姿重新启动移位器（不重启的话，它会按 s 的高度平移，等于没抬）。不再查起始区域
  插的 20 步    状态和观测历史照常更新；不采样，不取随机数，不问完成谓词，不算进开炉子的 300 步。随机流在 s 那一步已经重设好了
"""
import json

import numpy as np

from cerebel.control import ControlAdapter
from cerebel.evaluation import pickwait as pw
from cerebel.evaluation.cap import LightArm
from cerebel.evaluation.pickwait_design import CARRIERS, PHRASE, PICK
from cerebel.evaluation.redirect_design import BOWL, DONE_HOLD, TEXT
from cerebel.evaluation.retreat_design import INSERT, NEED, NOT_CLEAR, WAYS
from cerebel.protocols import PolicyAction
from cerebel.runtime import Repositioner, StallDetector
from cerebel.runtime.pickwait import OPEN
from cerebel.runtime.skills import run_skill_episode
from cerebel.upper.waiting import WaitPlanner


class RetreatMiddle(pw.Recorded):
    def __init__(self, *args, way, **kw):
        super().__init__(*args, **kw)
        self.rise, self.need = WAYS[way], NEED if way == "retreat" else None

    def reset(self, state, seed):
        super().reset(state, seed)
        self.away, self.inserts = None, []                          # 正在插时：已经走了几步；每次插的起点、净升高

    def _begin(self, text):
        super()._begin(text)
        if self.rise is None or not self.repositioning:
            return
        p, self.repositioning, self.away = self.state["eef_pos"], False, 0
        self.hold = (p + np.array([0.0, 0.0, self.rise]), self.state["eef_quat"].copy(), OPEN)
        self.inserts.append({"step": self.step, "z": float(p[2]), "rise": None})

    def act(self):
        cmd = super().act()
        self.now["away"] = 0 if self.away is None else self.away + 1
        return cmd

    def observe(self, state):
        ev = super().observe(state)                                 # 插的时候是停住的：只更新状态和观测历史
        if self.away is None:
            return ev
        self.away += 1
        return self._mark(self._leave()) if self.away == INSERT else None

    def _leave(self):
        """插满 20 步那一刻：没退开就交还，否则从此刻的位姿启动移位器。"""
        x, self.away = self.inserts[-1], None
        x["rise"] = float(self.state["eef_pos"][2]) - x["z"]
        if self.need is not None and x["rise"] < self.need:
            self._stop(OPEN)
            return self._event("handback", why=NOT_CLEAR, rise=x["rise"])
        self.hold, r = None, self.start_regions[self.instruction]
        self.repositioning = self.repositioner.start(self.state, r["pos_mean"], r["quat_mean_xyzw"])
        return None


class RetreatLog(pw.PickLog):
    """C 的逐步记录，原有各列的含义不变（插的那 20 步：stage = 2，hold = −1，phase = −1，instr = −1），另加：
      away [T]     插的第几步，0 = 不在插
      cap_ 开头    轻的手臂记录（cap.LightArm）：每步的 7 个关节角，关节 4、6 的限位反力，机器人碰着的每一对刚体"""

    def start(self, state):
        super().start(state)
        self.arm = LightArm(self.scene.physics)                     # 仿真是 reset 时新建的，落稳以后才挂上
        self.arm.attach()

    def before_step(self, now, action, cmd):
        super().before_step(now, action, cmd)
        self._add(away=np.int8(now["away"]))

    def arrays(self, meta):
        return {**super().arrays(meta), **self.arm.finish()}


def run_retreat(scene, kit, task, init, log=None, middle=RetreatMiddle):
    """跑一个回合 → 可以写进 JSON 的结果。接线照抄 pickwait.run_pickwait 明说的那一路，只把中间层换成 RetreatMiddle；跑"原样"与 C 的旧记录逐位相同由入口核对。"""
    state = scene.reset(init, seed=task["seed"])
    spec, ctl, k = scene.state_spec, scene.control_spec, task["target"]
    mid = middle(kit.policy, kit.cfg, kit.encode, lambda t: scene.check(kit.goals[t]), name_emb=kit.name_emb, stall=StallDetector(), device=kit.device, start_regions=kit.regions, repositioner=Repositioner(), done_hold=DONE_HOLD,
                 pick=PICK, carrier=CARRIERS[task["carrier"]], i_obj=spec.objects.index(BOWL), places=TEXT.values(), max_pos=ctl.pos_scale * ctl.limit, max_rot=ctl.rot_scale * ctl.limit, way=task["way"])
    planner = WaitPlanner(PICK, [(task["wait"], TEXT[k])], then=task["then"], tail=task["tail"])
    adapter, now = ControlAdapter(kit.action_spec, ctl), {}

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
            log.after_step(now["state"], 0 if mid.now["hold"] else mid.done_count)

    if log is not None:
        log.start(state)
    out = run_skill_episode(planner, mid, PHRASE, state, task["seed"], env_step, adapter=adapt, tick_every=1, on_step=on_step, max_total_steps=1000 - scene.settle_steps)
    res = {"steps": out["steps"], "finish": out["finish"], "events": out["events"], "commands": out["commands"], "trace": planner.trace, "marks": mid.marks, "f": mid.f, "z0": mid.z0, "samples": mid.samples, "inserts": mid.inserts,
           "start_checks": mid.status().start_checks, "control": adapter.pop_stats(), "limit": 1000 - scene.settle_steps, "n_obs_steps": kit.cfg.n_obs_steps, "n_action_steps": kit.cfg.n_action_steps, "carrier_text": mid.carrier}
    return json.loads(json.dumps(res, ensure_ascii=False, default=lambda v: v.item()))


# ======================================================================
# 手指离碗沿多高（离线，只用来解释）
# ======================================================================
class Clearance:
    """某一刻，左右两根手指的最低处各比碗沿高多少（厘米，负 = 还在碗沿以下）。手指 = 手指网格和指垫盒的碰撞几何，碗沿 = 碗的碰撞盒顶点里最高的。
    用 MuJoCo 在一份副本上摆出记录的 qpos，只算几何，不动原来的仿真。"""

    def __init__(self, physics):
        import copy

        import mujoco
        self.mj, self.m, self.d = mujoco, physics.mj_model, copy.copy(physics.mj_data)
        m, body = self.m, lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n)
        hand = {body(f"gripper0_{s}finger"): s for s in ("left", "right")}
        self.points = {"left": [], "right": [], "bowl": []}
        bowl = body(f"{BOWL}_main")
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            who = hand.get(b) or hand.get(int(m.body_parentid[b])) or ("bowl" if m.body_rootid[b] == bowl else None)
            if who is None or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                v = m.geom_size[g] * np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and who != "bowl":
                i = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]].astype(float)
            else:
                raise RuntimeError(f"{who} 有一个没料到的碰撞几何：第 {g} 个，类型 {m.geom_type[g]}")
            self.points[who].append((g, v))
        if not all(self.points.values()):
            raise RuntimeError(f"没有找全手指和碗的碰撞几何：{ {k: len(v) for k, v in self.points.items()} }")

    def __call__(self, flat):
        """flat：扁平仿真状态 [time, qpos, qvel]。→ (左指, 右指)。"""
        m, d = self.m, self.d
        d.qpos[:] = flat[1:1 + m.nq]
        self.mj.mj_kinematics(m, d)
        z = {k: [(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2] for g, v in x] for k, x in self.points.items()}
        rim = max(v.max() for v in z["bowl"])
        return tuple(100 * float(min(v.min() for v in z[s]) - rim) for s in ("left", "right"))


if __name__ == "__main__":
    from cerebel.evaluation import retreat_synth
    retreat_synth.main()
