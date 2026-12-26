"""移位时给"保持朝向"的力气封顶：移位器的子类、一条链的接线、轻的手臂记录（设计见 docs/gen2/reposition_cap.md 第 3、7 节）。场景由调用方给，本模块导入时不载入 LIBERO。

    out = run_chain(scene, kit, 第一句, 第二句, seed, init, fixtures, way="cap3", log=...)

CapRepositioner 只改平移、下降两相发出的转动命令，别的都是原来的 Repositioner：
  cap > 0    转动超过 cap 才沿原来的方向缩到 cap；没超过的那一步原样返回原来的命令（不乘完再除，逐位不变）
  cap = 0    松开：沿原来的转轴只转 1e−6 弧度；原来恰好是 0 时用 z 轴。不能发 0：控制器收到全 0 的转动会沿用旧的朝向目标
run_chain 照抄 handoff.run_chain 的十步那一支，只多了移位器可换、两句话随便给；跑"原样"与旧记录逐位相同由入口核对。
"""
import numpy as np

from cerebel.control import ControlAdapter
from cerebel.envs.libero.armlog import ArmRecorder, limit_rows, normal_forces
from cerebel.evaluation.cap_design import OFFSET, TINY, WAYS
from cerebel.evaluation.handoff import ChainLog, StageMiddle
from cerebel.evaluation.handoff_design import HOLDS
from cerebel.protocols import EefDelta
from cerebel.runtime import MAX_INSTR_STEPS, Repositioner, StallDetector, run_episode
from cerebel.upper import ScriptedPlanner

SUB = 25


class CapRepositioner(Repositioner):
    def __init__(self, cap, **kw):
        super().__init__(**kw)
        self.cap = cap

    def action(self, state):
        cmd = super().action(state)
        if self.phase_name not in ("move_xy", "lower"):
            return cmd
        a = np.linalg.norm(cmd.drot)
        if self.cap == 0:
            return EefDelta(dpos=cmd.dpos, drot=TINY * (cmd.drot / a if a > 0 else np.array([0.0, 0.0, 1.0])), gripper=cmd.gripper)
        return cmd if a <= self.cap else EefDelta(dpos=cmd.dpos, drot=cmd.drot * (self.cap / a), gripper=cmd.gripper)


def repositioner(way):
    return Repositioner() if WAYS[way] is None else CapRepositioner(WAYS[way])


def run_chain(scene, kit, t1, t2, seed, init, fixtures=None, way="as_is", log=None, chain="D"):
    """第一句谓词连续 10 步报完成 → 换第二句（要移位就先移）→ 第二句报完成或超时。返回的各项与 handoff.run_chain 的同名同义。"""
    goal1, goal2 = kit.goals[t1], kit.goals[t2]
    state = scene.reset(init, seed=seed, fixtures=fixtures)
    mid = StageMiddle(kit.policy, kit.cfg, kit.encode, lambda t: scene.check(kit.goals[t]), name_emb=kit.name_emb, stall=StallDetector(), max_instr_steps=MAX_INSTR_STEPS, device=kit.device, start_regions=kit.regions,
                      repositioner=repositioner(way), first_hold=HOLDS["p10"], seed2_offset=OFFSET)
    planner, adapter, now = ScriptedPlanner({chain: [t1, t2]}), ControlAdapter(kit.action_spec, scene.control_spec), {}

    def env_step(cmd):
        if log is not None:
            log.before_step(mid.issued, cmd)
        now["state"] = scene.step(cmd)
        return now["state"]

    def on_step(ev, cmds):
        if log is not None:
            log.after_step(now["state"], lambda: scene.check(goal1), lambda: scene.check(goal2))

    if log is not None:
        log.start(state)
    out = run_episode(planner, mid, chain, state, seed, env_step, adapter=adapter, on_step=on_step, max_total_steps=1000 - scene.settle_steps)
    done = {e["instruction"]: e["step"] for e in out["events"] if e["kind"] == "done"}
    end, r, r2 = [bool(scene.check(goal1)), bool(scene.check(goal2))], done.get(t1), done.get(t2)
    return {"chain": chain, "arm": "p10", "seed": seed, "second": True, "r": r, "r2": r2, "steps": out["steps"], "finish": out["finish"], "success": all(end), "strict": bool(all(end) and r2 is not None), "end_pred": end, "stage_end": mid.stage,
            "holds": mid.holds, "seeds": mid.seeds, "start_checks": mid.status().start_checks, "events": out["events"], "commands": out["commands"], "trace": planner.trace, "control": adapter.pop_stats()}


# ======================================================================
# 记录
# ======================================================================
class LightArm(ArmRecorder):
    """正式批用的轻记录：同 ArmRecorder 一样包住 sim.step、同样的时刻读，但每步只留汇总，键以 cap_ 开头：
      cap_q [T, 7]                     这一步第 0 个子步开始时的 7 个关节角（弧度）
      cap_goal_ori、cap_ee_ori [T, 3, 3]   第 0 个子步里控制器的朝向目标，和它更新目标那一刻读到的末端朝向
      cap_limit [T, 2, 2]              关节 4、6 的限位反力在这一步里的最大值（牛·米），后一维 = 下限、上限；没有约束行为 0
      cap_contact_step、cap_contact_body [C, 2]（cap_bodies 的下标）、cap_contact_force、cap_contact_subs   机器人碰着的每一对刚体每步一行：最大法向力（同一子步各点相加，牛）、碰了几个子步"""

    def attach(self):
        super().attach()
        self.touch, self.two = {}, [self.joints.index(f"robot0_joint{i}") for i in (4, 6)]

    def _before(self):
        if self.n % SUB == 0:
            self._add(q=self.d.qpos[self.qpos], goal_ori=self.ctrl.goal_ori, ee_ori=self.ctrl.ee_ori_mat, limit=np.zeros((2, 2)))

    def _after(self):
        m, d, step = self.m, self.d, self.n // SUB
        for j, side, force in zip(*limit_rows(m, d)[:3]):
            if j in self.two:
                box = self.rows["limit"][-1]
                box[self.two.index(j), int(side > 0)] = max(box[self.two.index(j), int(side > 0)], force)
        if d.ncon:
            body = np.stack([m.geom_bodyid[np.asarray(d.contact.geom1)], m.geom_bodyid[np.asarray(d.contact.geom2)]], axis=1)
            hit, got = np.flatnonzero(self.robot[body].any(1)), {}
            for (a, b), f in zip(np.sort(body[hit], axis=1), normal_forces(m, d, hit)):
                got[int(a), int(b)] = got.get((int(a), int(b)), 0.0) + f
            for k, f in got.items():
                x = self.touch.setdefault((step, *k), [0.0, 0])
                x[0], x[1] = max(x[0], f), x[1] + 1

    def arrays(self):
        if self.n % SUB:
            raise RuntimeError(f"子步数 {self.n} 不是 {SUB} 的倍数")
        k = np.array(sorted(self.touch), dtype=np.int64).reshape(-1, 3)
        v = np.array([self.touch[tuple(x)] for x in k.tolist()], dtype=np.float64).reshape(-1, 2)
        return {**{f"cap_{n}": np.array(x) for n, x in self.rows.items()}, "cap_contact_step": k[:, 0], "cap_contact_body": k[:, 1:].astype(np.int16), "cap_contact_force": v[:, 0], "cap_contact_subs": v[:, 1].astype(np.int16), "cap_bodies": np.array(self.bodies)}


class CapLog(ChainLog):
    """小闭环的逐步记录 + 手臂记录。full：首批，手臂逐子步全记（jam_ 开头，与移位诊断相同）；否则只留每步的汇总（cap_ 开头）。goal 只决定记哪个物体、哪个标记点的几何和接触；pred、pred2 是两件事各自的谓词。"""

    def __init__(self, scene, goal, full, goals):
        super().__init__(scene, goal)
        self.full, self.goals, self.start_pred = full, goals, None

    def start(self, state):
        super().start(state)
        self.start_pred = [bool(self.scene.check(g)) for g in self.goals]      # 起点上两件事的谓词
        self.arm = (ArmRecorder if self.full else LightArm)(self.scene.physics)      # 仿真是 reset 时新建的，落稳以后才挂上
        self.arm.attach()

    def arrays(self, meta):
        return {**super().arrays(meta), **self.arm.finish()}


# ======================================================================
# 末步的力矩拆分（没救回的才用）
# ======================================================================
class TorqueSplit:
    """某个子步关节 1～7 的请求力矩拆成：位置项、朝向项、零空间项、重力和科氏补偿。用 MuJoCo 在一份副本上做前向计算，不动原来的仿真。"""

    def __init__(self, physics):
        import copy

        import mujoco
        self.mj, self.m, self.d, c = mujoco, physics.mj_model, copy.copy(physics.mj_data), physics.arm_controller()
        jid = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"robot0_joint{i}") for i in range(1, 8)]
        fid = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"gripper0_finger_joint{i}") for i in (1, 2)]
        self.qp, self.dv, self.fp, self.eef = self.m.jnt_qposadr[jid], self.m.jnt_dofadr[jid], self.m.jnt_qposadr[fid], mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, c.eef_name)
        self.kp, self.kd, self.q0 = np.asarray(c.kp, float), np.asarray(c.kd, float), np.asarray(c.initial_joint, float)

    def __call__(self, rec, i):
        """第 i 个子步（从 0 数）→ [4, 7]，和与记录的请求力矩之差的最大值。rec 要有 jam_ 的逐子步记录。"""
        mj, m, d, dv, q, qd = self.mj, self.m, self.d, self.dv, rec["jam_q"][i], rec["jam_qd"][i]
        d.qpos[self.qp], d.qpos[self.fp], d.qvel[:] = q, rec["state_gripper_qpos"][i // SUB], 0
        d.qvel[dv] = qd
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        M, jp, jo = np.zeros((m.nv, m.nv)), np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mj.mj_fullM(m, M, d.qM)
        mj.mj_jacSite(m, d, jp, jo, self.eef)
        M, jp, jo = M[np.ix_(dv, dv)], jp[:, dv], jo[:, dv]
        inv, both = np.linalg.inv(M), np.vstack([jp, jo])
        lam = lambda A: np.linalg.pinv(A @ inv @ A.T)
        eo = 0.5 * np.cross(rec["jam_ee_ori"][i].T, rec["jam_goal_ori"][i].T).sum(0)
        pos = jp.T @ lam(jp) @ (self.kp[:3] * (rec["jam_goal_pos"][i] - rec["jam_ee_pos"][i]) - self.kd[:3] * (jp @ qd))
        ori = jo.T @ lam(jo) @ (self.kp[3:] * eo - self.kd[3:] * (jo @ qd))
        null = (np.eye(7) - inv @ both.T @ lam(both) @ both).T @ (M @ (10 * (self.q0 - q) - 2 * np.sqrt(10) * qd))
        out = np.array([pos, ori, null, d.qfrc_bias[dv]])
        return out, float(np.abs(out.sum(0) - rec["jam_tau_req"][i]).max())


if __name__ == "__main__":
    from cerebel.evaluation import cap_synth
    cap_synth.main()
